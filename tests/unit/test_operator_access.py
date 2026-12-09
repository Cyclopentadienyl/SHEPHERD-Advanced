"""
D8's one check, its FastAPI dependency and its Gradio helper (M5-1).
====================================================================
`PLAN_TEST_RESULTS.md` D8 and §6 ("M5's boundaries"): an operator control is
allowed only under deployment mode M1, for a request that arrived on a loopback
socket, carries no forwarding header, is addressed to a loopback host, when
it carries an Origin comes from that same address, and is not reported by the
browser as sent from another site (``Sec-Fetch-Site``). The check reads the
triggering request's own scope (never ``scope["client"]``), fails closed, and
its refusals name the condition without repeating a header's value.

The acceptance (§6): "a direct call to a gated API route or Gradio event meets
the same D8 check". The Gradio events are called here through Gradio's own HTTP
API on the real dashboard, as `gradio_client` or a script would call them.

Module: tests/unit/test_operator_access.py
"""
from __future__ import annotations

import inspect
import json
import os

from pathlib import Path

import pytest

gr = pytest.importorskip("gradio")

from src.webui.components.chips import LOCK, OPERATOR_ONLY  # noqa: E402
from src.utils.operator_access import (  # noqa: E402
    CONDITIONS,
    FORWARDING_HEADERS,
    OperatorAccess,
    check_operator_access,
)
from tests.fixtures.operator_access import (
    OPERATOR_BASE_URL,
    gradio_request,
    http_scope,
    operator_mode,
)

M1 = {"SHEPHERD_DEPLOYMENT_MODE": "M1"}
#: A value no refusal may repeat: header values are the client's.
CANARY = "canary-7f3a"


def check(scope, environ=M1) -> OperatorAccess:
    return check_operator_access(scope, environ=environ)


# --------------------------------------------------------------------------- allowed
@pytest.mark.parametrize("server, host, origin", [
    (("127.0.0.1", 8264), "127.0.0.1:8264", None),
    (("127.0.0.1", 8264), "127.0.0.1:8264", "http://127.0.0.1:8264"),
    (("127.0.0.1", 443), "localhost", "https://localhost"),
    (("127.0.0.1", 8264), "LocalHost:8264", "http://localhost:8264"),
    (("::1", 8264), "[::1]:8264", "http://[::1]:8264"),
    (("::ffff:127.0.0.1", 8264), "127.0.0.1:8264", None),
    (["127.0.0.53", 8264], "localhost:9000", None),
], ids=["no-origin", "same-origin", "https-default-port", "host-case", "ipv6", "v4-mapped",
        "other-loopback-and-forwarded-port"])
def test_m1_on_loopback_from_the_dashboard_itself_is_allowed(server, host, origin):
    headers = [("origin", origin)] if origin else []
    decision = check(http_scope(server, host=host, headers=headers))
    assert decision.allowed and decision.condition == "enabled"
    assert decision.refusal is None
    assert decision.as_status() == {"enabled": True, "condition": "enabled",
                                    "reason": decision.reason}


def test_the_client_address_is_never_read():
    """uvicorn rewrites ``client`` from X-Forwarded-For; only ``server``, the
    socket that accepted the request, decides."""
    lan_server = http_scope(("192.0.2.10", 8264))
    lan_server["client"] = ["127.0.0.1", 50000]
    assert check(lan_server).condition == "not_loopback"
    lan_client = http_scope()
    lan_client["client"] = ["192.0.2.99", 50000]
    assert check(lan_client).allowed
    del lan_client["client"]
    assert check(lan_client).allowed


# --------------------------------------------------------------------------- refused
@pytest.mark.parametrize("environ, says", [
    ({}, "started from its desktop entry or launch_shepherd.sh"),
    ({"SHEPHERD_DEPLOYMENT_MODE": ""}, "started from its desktop entry or launch_shepherd.sh"),
    ({"SHEPHERD_DEPLOYMENT_MODE": "m1"}, "is not M1 (the value is compared exactly)"),
    ({"SHEPHERD_DEPLOYMENT_MODE": " M1"}, "is not M1 (the value is compared exactly)"),
    ({"SHEPHERD_DEPLOYMENT_MODE": "M3"}, "is not M1 (the value is compared exactly)"),
])
def test_without_mode_m1_every_request_is_refused(environ, says):
    decision = check(http_scope(), environ)
    assert (decision.allowed, decision.condition) == (False, "deployment_mode")
    assert says in decision.reason and "read-only" in decision.reason


#: The environment the launcher's local start gives the service (UI-06, D06):
#: its mark and the loopback bind it passes to startup; no mode set.
LOCAL_START = {"SHEPHERD_LOCAL_ENTRY": "1", "SHEPHERD_BIND_HOST": "127.0.0.1"}


def test_the_local_start_enables_controls_only_through_d8_s_own_check():
    """The local default mode is one of D8's conditions, like an explicit M1:
    a loopback request is allowed, and every other condition still refuses
    (no setup route skips them)."""
    assert check(http_scope(), LOCAL_START).allowed
    assert check(http_scope(("192.0.2.10", 8264)), LOCAL_START).condition == "not_loopback"
    assert check(http_scope(headers=[("X-Forwarded-For", "203.0.113.9")]),
                 LOCAL_START).condition == "forwarding_header"
    assert not check(http_scope(host="evil.example:8264"), LOCAL_START).allowed


@pytest.mark.parametrize("environ", [
    {**LOCAL_START, "SHEPHERD_DEPLOYMENT_MODE": "read-only"},
    {**LOCAL_START, "SHEPHERD_DEPLOYMENT_MODE": "m1"},
    {**LOCAL_START, "SHEPHERD_BIND_HOST": "0.0.0.0"},
    {"SHEPHERD_LOCAL_ENTRY": "1"},
], ids=["explicit-read-only", "explicit-other", "network-bind", "no-bind-host"])
def test_the_local_start_never_upgrades_an_explicit_mode_or_a_network_bind(environ):
    decision = check(http_scope(), environ)
    assert (decision.allowed, decision.condition) == (False, "deployment_mode")
    assert "read-only" in decision.reason


def test_the_mode_is_read_at_each_check(monkeypatch):
    scope = http_scope()
    assert check_operator_access(scope).condition == "deployment_mode"
    operator_mode(monkeypatch)
    assert check_operator_access(scope).allowed
    monkeypatch.delenv("SHEPHERD_DEPLOYMENT_MODE")
    assert not check_operator_access(scope).allowed


def test_the_host_check_reads_the_loopback_names(monkeypatch):
    """M5-3 review ARCH-6: the set of loopback Host names was a constant the
    check never read (a second copy in a regex); the check now reads it, so
    editing the set changes what is allowed."""
    from src.utils import operator_access

    scope = http_scope(("127.0.0.1", 8264), host="127.0.0.1:8264")
    assert check(scope).allowed
    monkeypatch.setattr(operator_access, "LOOPBACK_HOST_NAMES", ("localhost", "[::1]"))
    assert check(scope).condition == "host_not_loopback"
    assert check(http_scope(("127.0.0.1", 8264), host="localhost:8264")).allowed


@pytest.mark.parametrize("host", ["localhost:", "localhost:abc", "user@localhost",
                                  "localhost.", "127.1", "[::1", "::1", "localhost:65536",
                                  "[::2]:80", "localhost:80:80", ""])
def test_a_host_that_only_looks_like_loopback_is_refused(host):
    assert check(http_scope(("127.0.0.1", 8264), host=host)).condition == "host_not_loopback"


class _Exploding(dict):
    def get(self, *args, **kwargs):
        raise RuntimeError("unreadable")


@pytest.mark.parametrize("scope", [
    None,
    "not a scope",
    {"type": "lifespan"},
    http_scope(server=None),
    {**http_scope(), "server": ["127.0.0.1"]},
    {**http_scope(), "server": [None, 8264]},
    {**http_scope(), "server": "127.0.0.1:8264"},
    {**http_scope(), "headers": None},
    {**http_scope(), "headers": "host: 127.0.0.1"},
    {**http_scope(), "headers": [("host", "127.0.0.1")]},
    {**http_scope(), "headers": [(b"host",)]},
    _Exploding(http_scope()),
], ids=["none", "string", "lifespan", "no-server", "server-one-item", "server-no-host",
        "server-string", "headers-none", "headers-string", "headers-text", "header-half",
        "raises"])
def test_a_request_that_cannot_be_read_is_refused(scope):
    decision = check(scope)
    assert (decision.allowed, decision.condition) == (False, "unreadable_request")
    assert "fails closed" in decision.reason


@pytest.mark.parametrize("server", [
    ("192.0.2.10", 8264), ("0.0.0.0", 8264), ("testserver", 80), ("localhost", 8264),
    ("::ffff:192.0.2.1", 8264), ("fe80::1", 8264), ("/run/shepherd.sock", None),
], ids=["lan", "wildcard", "testclient-default", "a-name", "mapped-lan", "link-local",
        "unix-socket"])
def test_a_request_that_did_not_arrive_on_loopback_is_refused(server):
    decision = check(http_scope(server))
    assert (decision.allowed, decision.condition) == (False, "not_loopback")
    assert "ssh -L" in decision.reason


@pytest.mark.parametrize("name", FORWARDING_HEADERS)
def test_every_forwarding_header_is_refused_by_name_never_by_value(name):
    spelled = "-".join(part.capitalize() for part in name.split("-"))
    decision = check(http_scope(headers=[(spelled, CANARY)]))
    assert (decision.allowed, decision.condition) == (False, "forwarding_header")
    assert f"({name})" in decision.reason and CANARY not in decision.reason


def test_the_forwarding_list_is_the_extended_one():
    assert set(FORWARDING_HEADERS) == {
        "forwarded", "x-forwarded-for", "x-forwarded-host", "x-forwarded-proto", "x-real-ip",
        "x-original-forwarded-for", "cf-connecting-ip", "true-client-ip"}


@pytest.mark.parametrize("hosts", [
    [f"{CANARY}.example"], [f"{CANARY}.example:8264"], ["127.0.0.2:8264"], ["localhost."],
    ["127.0.0.1:99999"], ["127.0.0.1:"], ["[::1]x"], [], ["127.0.0.1", "localhost"],
], ids=["rebinding-name", "rebinding-name-port", "other-loopback-address", "trailing-dot",
        "port-out-of-range", "empty-port", "junk", "missing", "repeated"])
def test_a_host_that_is_not_a_loopback_name_is_refused(hosts):
    scope = http_scope(host=None, headers=[("host", value) for value in hosts])
    decision = check(scope)
    assert (decision.allowed, decision.condition) == (False, "host_not_loopback")
    assert "DNS-rebinding" in decision.reason and CANARY not in decision.reason


@pytest.mark.parametrize("origins", [
    [f"https://{CANARY}.example"], ["null"], ["http://127.0.0.1:9999"],
    ["http://localhost:8264"], ["http://127.0.0.1:8264/"], ["ftp://127.0.0.1:8264"],
    ["http://127.0.0.1:8264", "http://127.0.0.1:8264"],
], ids=["foreign-site", "null", "other-port", "other-name", "with-path", "other-scheme",
        "repeated"])
def test_an_origin_other_than_this_address_is_refused(origins):
    scope = http_scope(host="127.0.0.1:8264", headers=[("origin", o) for o in origins])
    decision = check(scope)
    assert (decision.allowed, decision.condition) == (False, "origin_mismatch")
    assert "another website" in decision.reason and CANARY not in decision.reason


#: The headers a browser sends with an image another site's page loads: no
#: Origin on a GET in no-cors mode, so only Sec-Fetch-Site says where it came from.
CROSS_SITE_IMAGE = [("sec-fetch-site", "cross-site"), ("sec-fetch-mode", "no-cors"),
                    ("sec-fetch-dest", "image")]


@pytest.mark.parametrize("sites", [
    ["cross-site"], ["same-site"], ["CROSS-SITE"], [CANARY], [""],
    ["same-origin", "same-origin"], ["same-origin", "cross-site"],
], ids=["cross-site", "same-site", "uppercase", "unknown-value", "empty", "repeated",
        "repeated-mixed"])
def test_a_request_another_site_sent_is_refused_though_it_carries_no_origin(sites):
    """A GET another site's page makes with an image, a script or a link
    carries no Origin; the browser says where it came from in Sec-Fetch-Site,
    and only ``same-origin`` and ``none`` (the address bar) pass."""
    scope = http_scope(headers=[("sec-fetch-site", s) for s in sites]
                       + [("sec-fetch-mode", "no-cors"), ("sec-fetch-dest", "image")])
    decision = check(scope)
    assert (decision.allowed, decision.condition) == (False, "cross_site")
    assert "another website" in decision.reason and CANARY not in decision.reason


@pytest.mark.parametrize("site", ["same-origin", "none", "Same-Origin"])
def test_a_request_from_the_dashboard_or_the_address_bar_is_allowed(site):
    with_origin = http_scope(headers=[("origin", "http://127.0.0.1:8264"),
                                      ("sec-fetch-site", site)])
    without = http_scope(headers=[("sec-fetch-site", site)])
    assert check(with_origin).allowed and check(without).allowed


def test_the_conditions_are_checked_in_order():
    """Mode first, then readable, loopback, forwarding, Host, Origin,
    Sec-Fetch-Site: the first that fails is the one reported."""
    everything_wrong = http_scope(("192.0.2.10", 8264), host="evil.example",
                                  headers=[("x-forwarded-for", "1.2.3.4"),
                                           ("origin", "https://evil.example")])
    assert check(everything_wrong, {}).condition == "deployment_mode"
    assert check(everything_wrong).condition == "not_loopback"
    everything_wrong["server"] = ["127.0.0.1", 8264]
    assert check(everything_wrong).condition == "forwarding_header"
    everything_wrong["headers"] = [h for h in everything_wrong["headers"]
                                   if h[0] != b"x-forwarded-for"]
    assert check(everything_wrong).condition == "host_not_loopback"
    everything_wrong["headers"] = [(b"host", b"127.0.0.1:8264"), (b"origin", b"https://x"),
                                   (b"sec-fetch-site", b"cross-site")]
    assert check(everything_wrong).condition == "origin_mismatch"
    everything_wrong["headers"][1] = (b"origin", b"http://127.0.0.1:8264")
    assert check(everything_wrong).condition == "cross_site"


def test_every_refusal_says_nothing_was_done_and_names_a_condition():
    """The refusal says its reason's plain words, "Nothing was done.", then
    the reason's codes in one trailing "Ref:" (`reason_parts`)."""
    from src.utils.operator_access import reason_parts

    decision = check(http_scope(("192.0.2.10", 8264)))
    text, ref = reason_parts(decision.reason)
    assert decision.refusal == f"Refused: {text} Nothing was done. Ref: {ref}"
    assert "ssh -L" in ref and "ssh -L" not in text
    assert decision.condition in CONDITIONS
    assert decision.as_status()["enabled"] is False
    # Both deployment guides quote this refusal as it reads (T06-D1 review:
    # they kept the words before R-9's residual, "Nothing was done." last).
    repo = Path(__file__).resolve().parents[2]
    for guide in ("deployment-guide.en.md", "deployment-guide.md"):
        assert f"\n{decision.refusal}\n" in (repo / guide).read_text(encoding="utf-8"), guide


def every_refusal() -> dict:
    """D8's refusal for every condition it can report, both deployment-mode
    reasons included (no mode set, a mode other than M1), each from a
    request the check refuses for that condition."""
    return {
        "deployment_mode (unset)": check(http_scope(), {}),
        "deployment_mode (other)": check(http_scope(), {"SHEPHERD_DEPLOYMENT_MODE": "M3"}),
        "unreadable_request": check(None),
        "not_loopback": check(http_scope(("192.0.2.10", 8264))),
        "forwarding_header": check(http_scope(headers=[("x-original-forwarded-for", CANARY)])),
        "host_not_loopback": check(http_scope(host="evil.example:8264")),
        "origin_mismatch": check(http_scope(headers=[("origin", "https://evil.example")])),
        "cross_site": check(http_scope(headers=[("sec-fetch-site", "cross-site")])),
    }


@pytest.mark.parametrize("name, decision", every_refusal().items(), ids=list(every_refusal()))
def test_every_refusal_reason_reads_answer_first_with_its_codes_last(name, decision):
    """R-9's residual (the WebUI skill's §5): the D8 chip's ⓘ appends this
    reason and the API's refusal says it, and the reasons ran to 25-59 words
    with sentences of up to 49 ("This request was made by a page that is not
    this dashboard: the browser reports it as sent from another site or…"),
    "D8" and "M1" in their words and the mode's "Ref:" mid-sentence. Each is
    now plain words, answer first, in sentences of at most 20 words with no
    code, and its codes in one trailing "Ref:"; which condition refuses, and
    in what order, is unchanged (the tests above)."""
    import re

    from src.utils.operator_access import reason_parts
    from src.webui.components.help import CODE

    assert decision.condition in CONDITIONS and not decision.allowed
    text, ref = reason_parts(decision.reason)
    assert ref, name
    assert "Ref:" not in text and not CODE.search(text), (name, text)
    sentences = [part for part in re.split(r"(?<=[.!?:])\s+", text) if part]
    assert all(len(part.split()) <= 20 for part in sentences), (name, sentences)
    assert len(text.split()) <= 30, (name, text)
    assert CANARY not in decision.reason
    assert decision.refusal.endswith(f"Nothing was done. Ref: {ref}")


def test_the_check_imports_nothing_posix_only_nor_the_service():
    """Windows: the backend must not crash for want of a POSIX module; and the
    check sits in src.utils, below the API it serves."""
    import ast
    from pathlib import Path

    import src.utils.operator_access as module

    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    imported = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    imported |= {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import)
                 for alias in node.names}
    assert not imported & {"fcntl", "pwd", "grp", "resource", "termios", "fastapi", "gradio"}
    assert not any(name and name.startswith("src.api") for name in imported)


# --------------------------------------------------------------------------- the Gradio helper
def test_the_gradio_helper_reads_the_triggering_requests_scope(monkeypatch):
    from src.webui.operator_access import operator_access

    operator_mode(monkeypatch)
    assert operator_access(gradio_request()).allowed
    assert operator_access(gradio_request(("192.0.2.10", 8264))).condition == "not_loopback"


def test_the_gradio_helper_fails_closed_without_a_request(monkeypatch):
    import gradio as gr

    from src.webui.operator_access import operator_access

    operator_mode(monkeypatch)
    for request in (None, gr.Request(), gr.Request(scope=http_scope()), object()):
        decision = operator_access(request)
        assert (decision.allowed, decision.condition) == (False, "unreadable_request")


@pytest.mark.parametrize("queue", [True, False], ids=["queued", "queue-false"])
def test_the_helper_sees_the_request_that_triggered_the_event(monkeypatch, queue):
    """Under the queue and with ``queue=False`` alike, ``gr.Request.request``
    is the HTTP call that started the event (`call/<api>` or `run/<api>`), so
    the helper judges that caller's own arrival, Host and Origin. (`probe`'s
    annotation is resolved in this module's globals, as Gradio resolves a
    handler's, hence the module-level `gr`.)"""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.webui.operator_access import operator_access

    def probe(text, request: gr.Request):
        return operator_access(request).condition

    with gr.Blocks(analytics_enabled=False) as demo:
        box = gr.Textbox()
        gr.Button().click(probe, box, box, api_name="probe", queue=queue)
    app = gr.mount_gradio_app(FastAPI(), demo, path="/ui", run_history=False,
                              enable_monitoring=False, mcp_server=False, ssr_mode=False)
    operator_mode(monkeypatch)

    def condition(base_url, headers=None):
        with TestClient(app, base_url=base_url, headers=headers or {}) as client:
            if not queue:
                return client.post("/ui/gradio_api/run/probe",
                                   json={"data": ["x"]}).json()["data"][0]
            started = client.post("/ui/gradio_api/call/probe", json={"data": ["x"]}).json()
            stream = client.get(f"/ui/gradio_api/call/probe/{started['event_id']}").text
            return json.loads(stream.strip().splitlines()[-1][len("data:"):])[0]

    assert condition(OPERATOR_BASE_URL) == "enabled"
    assert condition("http://192.0.2.10") == "not_loopback"
    assert condition(OPERATOR_BASE_URL, {"Origin": "https://evil.example"}) == "origin_mismatch"


# --------------------------------------------------------------------------- the API
def _app_client(base_url=OPERATOR_BASE_URL, **kwargs):
    from fastapi.testclient import TestClient

    from src.api.main import app

    return TestClient(app, base_url=base_url, **kwargs)


def test_every_state_changing_route_takes_the_one_dependency():
    """Every POST on the API except diagnosis (C1, open by SPEC_4), and the
    checkpoint lists (C3), are gated by `require_operator_access`, and nothing
    else is: read-only routes stay open."""
    from fastapi.routing import APIRoute

    from src.api.main import app
    from src.api.operator_access import require_operator_access

    gated, open_routes = set(), set()
    for route in app.routes:
        if not isinstance(route, APIRoute):
            continue
        deps = [d.dependency for d in route.dependencies]
        assert deps in ([], [require_operator_access]), route.path
        for method in route.methods:
            (gated if deps else open_routes).add((method, route.path))
    assert gated == {
        ("POST", "/api/v1/pipeline/reload"), ("POST", "/api/v1/pipeline/stop"),
        ("POST", "/api/v1/training/start"), ("POST", "/api/v1/training/finetune"),
        ("POST", "/api/v1/training/branch"), ("POST", "/api/v1/training/stop"),
        ("GET", "/api/v1/training/checkpoints"), ("GET", "/api/v1/workspaces/{name}/checkpoints"),
        ("GET", "/api/v1/workspaces/{name}/family"),
    }
    assert {method for method, _ in open_routes} == {"GET", "POST"}
    assert [path for method, path in open_routes if method == "POST"] == ["/api/v1/diagnose"]
    # The UI configuration's route is retired (I10): its file was read by
    # nothing, and no route reads or writes it.
    assert not any(path == "/api/v1/pipeline/config" for _, path in gated | open_routes)
    # So is the browser receiver (the owner's rule of 2026-12-01, retired 2026-12-02): no
    # route takes a file from a browser.
    assert not any("/uploads" in path for _, path in gated | open_routes)


def test_no_route_of_the_service_takes_a_file_from_a_browser(monkeypatch):
    """**The client sees only the web interface, and every dataset and model exists only on
    the server** (the owner's rule of 2026-12-01). The browser receiver, ``POST
    /api/v1/uploads/{kind}``, is retired (2026-12-02): an operator's POST there, a body with
    it, is answered as no route at all (404). No route of the service reads a raw body, a
    form or a file: no endpoint takes an ``UploadFile``, a ``File`` or a ``Form``, and no code
    of the API streams or reads a request's body itself (the receiver's
    ``request.stream()``). At 22c32ac the route existed: this request, from an operator with
    no source files folder set, was answered 409 ("No source files folder is set, … Nothing
    was written."), where 404 is expected now. *Corrected 2026-12-02 (the lane's review
    SRV-3): this line said 201, the bytes staged.*"""
    import re as re_

    from fastapi import UploadFile
    from fastapi.params import File, Form
    from fastapi.routing import APIRoute

    from src.api.main import app

    operator_mode(monkeypatch)
    with _app_client("http://127.0.0.1") as client:
        for kind in ("mondo", "hpo", "phenotype_hpoa", "genes_to_phenotype", "cases"):
            answer = client.post(f"/api/v1/uploads/{kind}", params={"name": "f.obo"},
                                 content=b"format-version: 1.2\n",
                                 headers={"content-type": "application/octet-stream"})
            assert answer.status_code == 404, (kind, answer.status_code, answer.text)
    for route in app.routes:
        if not isinstance(route, APIRoute):
            continue
        assert "upload" not in route.path, route.path
        for name, param in inspect.signature(route.endpoint).parameters.items():
            assert param.annotation is not UploadFile, (route.path, name)
            assert not isinstance(param.default, (File, Form)), (route.path, name)
    api = Path(__file__).resolve().parents[2] / "src" / "api"
    for source in sorted(api.rglob("*.py")):
        text = source.read_text(encoding="utf-8")
        found = re_.findall(r"\.stream\(\)|await [a-z_]+\.body\(\)|\.form\(\)|UploadFile", text)
        assert not found, (source.name, found)


def test_every_refusal_d8_makes_on_the_api_closes_its_connection(monkeypatch):
    """B-R3 (the Datasets round's phase B review): every route D8 gates answers a request
    it refuses 403, in the service's one error shape, with ``connection: close``. D8 runs
    before a route reads its body, so a refused body may still be on the wire; kept open,
    the server went on reading and discarding all of it (40 MB measured on a real server,
    through the browser receiver retired on 2026-12-02). Fails before: the service's error
    handler dropped the headers an ``HTTPException`` carries, and D8's refusal set none."""
    from fastapi.routing import APIRoute

    from src.api.main import app
    from src.api.operator_access import require_operator_access

    operator_mode(monkeypatch)
    seen = {}
    with _app_client("http://192.0.2.10") as client:
        for route in app.routes:
            if not (isinstance(route, APIRoute) and [d.dependency for d in route.dependencies]
                    == [require_operator_access]):
                continue
            path = route.path.replace("{name}", "demo")
            for method in route.methods:
                answer = client.request(method, path, params={"name": "c.json"},
                                        content=b"{}" if method == "POST" else None)
                seen[(method, route.path)] = (answer.status_code, answer.headers.get("connection"),
                                              answer.json()["status_code"])
    assert len(seen) == 9 and not any("/uploads" in path for _, path in seen), sorted(seen)
    assert set(seen.values()) == {(403, "close", 403)}, seen


@pytest.mark.parametrize("path", [
    "/api/v1/hpo/search?q=seiz", "/api/v1/hpo/HP:0001250", "/api/v1/hpo/HP:0001250/ancestors",
    "/api/v1/hpo/HP:0001250/descendants", "/api/v1/disease/MONDO:0007947",
    "/api/v1/disease/MONDO:0007947/phenotypes", "/api/v1/disease/MONDO:0007947/genes",
])
def test_a_route_that_is_not_built_refuses_plainly_and_makes_nothing_up(path):
    """B56: these open routes answered fixed mock tables (Seizure, Marfan
    syndrome, SCN1A, FBN1) as if they were the ontology's and the graph's,
    while no page, script or test called them. Each now refuses with 501 and
    one sentence saying it is not built and what to use instead
    (`src.api.routes.not_built`), and answers nothing made up."""
    with _app_client() as client:
        answer = client.get(path)
    assert answer.status_code == 501, answer.text
    detail = answer.json()["error"]       # the service's one error shape
    assert " is not built: this service answers no made-up data in its place. " in detail
    assert "POST /api/v1/diagnose" in detail
    for made_up in ("Seizure", "Marfan", "SCN1A", "FBN1", "Phenotypic abnormality"):
        assert made_up not in answer.text, made_up


class _Served:
    """A pipeline a test serves, never run."""

    def get_pipeline_config(self):
        return {}


def test_the_stop_route_is_refused_before_the_stop_runs(monkeypatch):
    """I1: a request D8 refuses (here: arriving on a LAN address) gets 403
    before the stop runs, and the model stays served."""
    import src.api.main as api
    from src.api.routes import pipeline

    served = _Served()
    monkeypatch.setattr(api.app_state, "pipeline", served)
    monkeypatch.setattr(pipeline, "run_stop",
                        lambda request: pytest.fail("a refused request reached the stop"))
    operator_mode(monkeypatch)
    refused = _app_client("http://192.0.2.10").post("/api/v1/pipeline/stop", json={})
    assert refused.status_code == 403 and "Refused: " in refused.json()["error"]
    assert api.app_state.pipeline is served


@pytest.mark.parametrize("body", [None, [], {"expected_checkpoint_sha256": "abc"},
                                  {"checkpoint_path": "x"}],
                         ids=["empty", "list", "short-sha", "other-field"])
def test_the_stop_route_refuses_an_empty_or_wrong_body_and_stops_nothing(monkeypatch, body):
    """The stop's body is required (`PipelineStopRequest`, extra fields
    forbidden), so what D8 allows but is not a stop request is answered 422
    in validation: the deployment probe's ``[]`` stops nothing."""
    import src.api.main as api
    from src.api.routes import pipeline

    served = _Served()
    monkeypatch.setattr(api.app_state, "pipeline", served)
    monkeypatch.setattr(pipeline, "run_stop",
                        lambda request: pytest.fail("an invalid body reached the stop"))
    operator_mode(monkeypatch)
    client = _app_client()
    answer = (client.post("/api/v1/pipeline/stop") if body is None
              else client.post("/api/v1/pipeline/stop", json=body))
    assert answer.status_code == 422
    assert api.app_state.pipeline is served


def test_the_stop_closes_admission_as_it_arrives_and_drains_off_the_event_loop():
    """Checkpoint A's verification of I4: the stop's admission cut-off is set
    on arrival. Its route is ``async`` and its first statement closes
    admission (`begin_stop`, which waits for nothing), before any ``await``;
    the drain (`finish_stop`) runs in a thread. D8's dependency takes no
    worker thread either, so a stop is never queued behind diagnoses that
    hold every worker. The dashboard's stop (`run_stop`) is a plain `def`."""
    import ast
    import textwrap

    from src.api import operator_access
    from src.api.routes import pipeline

    assert inspect.iscoroutinefunction(pipeline.stop_pipeline)
    assert inspect.iscoroutinefunction(operator_access.require_operator_access)
    for blocking in (pipeline.run_stop, pipeline.begin_stop, pipeline.finish_stop):
        assert not inspect.iscoroutinefunction(blocking)
    tree = ast.parse(textwrap.dedent(inspect.getsource(pipeline.stop_pipeline)))
    body = tree.body[0].body
    statements = [node for node in body if not (isinstance(node, ast.Expr)
                                                and isinstance(node.value, ast.Constant))]
    assert ast.unparse(statements[0]) == "begun = begin_stop(request)"
    (only,) = [node for node in ast.walk(tree) if isinstance(node, ast.Await)]
    assert only.lineno > statements[0].lineno


def test_the_reload_route_is_refused_before_the_reload_runs(monkeypatch):
    from src.api.routes import pipeline

    monkeypatch.setattr(pipeline, "run_reload",
                        lambda request: pytest.fail("a refused request reached the reload"))
    operator_mode(monkeypatch)
    response = _app_client().post("/api/v1/pipeline/reload", json={"data_dir": "x"},
                                  headers={"Origin": f"https://{CANARY}.example"})
    assert response.status_code == 403
    assert "another website" in response.json()["error"] and CANARY not in response.text


def test_the_reload_route_runs_the_reload_in_a_worker_thread(monkeypatch):
    """The route calls `run_reload` in a worker thread, never on the event
    loop, as the dashboard's Load does (`test_confirm_returns_the_phase_and_
    the_served_model_changed_token`): the status, the health check and a stop
    answer while it builds (BACKLOG 28); two loads never run side by side
    (the lifecycle refuses the second), and a diagnosis accepted on the
    served model finishes on it."""
    import asyncio

    from src.api.routes import pipeline

    assert not inspect.iscoroutinefunction(pipeline.reload_pipeline)
    assert not inspect.iscoroutinefunction(pipeline.run_reload)
    where = []

    def reload_spy(request):
        try:
            asyncio.get_running_loop()
            where.append("event loop")
        except RuntimeError:
            where.append("worker thread")
        return pipeline._refused("spy", {})

    monkeypatch.setattr(pipeline, "run_reload", reload_spy)
    operator_mode(monkeypatch)
    _app_client().post("/api/v1/pipeline/reload", json={"data_dir": "x"})
    assert where == ["worker thread"]


@pytest.mark.parametrize("url, service", [
    ("/api/v1/training/checkpoints", "get_checkpoints"),
    ("/api/v1/workspaces/demo/checkpoints", "list_checkpoints"),
    ("/api/v1/workspaces/demo/family", "list_family"),
])
def test_another_sites_image_cannot_make_a_checkpoint_list_open_a_file(
        monkeypatch, url, service):
    """An ``<img>`` on another site's page sends a GET with no Origin; its
    Sec-Fetch-Site refuses it before a checkpoint is opened (C3), while the
    same address typed in the browser's address bar is served."""
    from src.api.services import server_lists
    from src.api.services.training_manager import training_manager

    reached = []
    monkeypatch.setattr(training_manager, "get_checkpoints",
                        lambda *a, **k: reached.append("get_checkpoints") or [])
    monkeypatch.setattr(server_lists, "list_checkpoints",
                        lambda *a, **k: reached.append("list_checkpoints")
                        or server_lists.Listing(()))
    monkeypatch.setattr(server_lists, "list_family",
                        lambda *a, **k: reached.append("list_family")
                        or server_lists.Listing(()))
    operator_mode(monkeypatch)
    image = dict(CROSS_SITE_IMAGE)
    refused = _app_client().get(url, headers=image)
    assert refused.status_code == 403 and reached == []
    assert "another website" in refused.json()["error"]
    typed = _app_client().get(url, headers={"Sec-Fetch-Site": "none",
                                            "Sec-Fetch-Mode": "navigate"})
    assert typed.status_code == 200 and reached == [service]


def test_the_status_route_answers_for_the_request_that_asks(monkeypatch):
    assert _app_client().get("/api/v1/system/operator-access").json()["condition"] == (
        "deployment_mode")
    operator_mode(monkeypatch)
    assert _app_client().get("/api/v1/system/operator-access").json()["enabled"] is True
    lan = _app_client("http://192.0.2.10").get("/api/v1/system/operator-access")
    assert lan.status_code == 200 and lan.json()["condition"] == "not_loopback"
    forwarded = _app_client().get("/api/v1/system/operator-access",
                                  headers={"X-Real-IP": CANARY})
    assert forwarded.json()["condition"] == "forwarding_header"
    assert CANARY not in forwarded.text


def test_the_deployment_settings_route_hides_every_path_from_a_request_d8_refuses(
        monkeypatch, tmp_path):
    """UI-06: ``GET /api/v1/settings/deployment`` is open and read-only, and
    answers the one view of the data locations (`deployment_view`). For a
    request D8 allows it shows the paths; for any other, what is set, from
    where and whether it is pending, and no path."""
    import json

    from src.config.deployment_settings import ENV_SETTINGS_FILE, FORMAT
    from src.utils import deployment_view

    root, registry = tmp_path / "ws-canary", tmp_path / "reg-canary"
    root.mkdir()
    registry.mkdir()
    settings = tmp_path / "settings" / "deployment.json"
    settings.parent.mkdir()
    settings.write_text(json.dumps({"format": FORMAT, "applied": {"workspaces_root": str(root)},
                                    "saved": {"workspaces_root": str(root)}}))
    monkeypatch.setenv(ENV_SETTINGS_FILE, str(settings))
    monkeypatch.delenv("SHEPHERD_WORKSPACES_ROOT", raising=False)
    monkeypatch.setenv("SHEPHERD_REGISTRY", str(registry))
    operator_mode(monkeypatch)
    shown = _app_client().get("/api/v1/settings/deployment")
    assert shown.status_code == 200
    answer = shown.json()
    assert answer["paths_shown"] is True and answer["operator_access"]["enabled"] is True
    fields = {field["key"]: field for field in answer["fields"]}
    assert fields["workspaces_root"]["in_effect"] == str(root.resolve())
    assert fields["workspaces_root"]["source"] == "saved"
    assert fields["registry"]["source"] == "environment"
    assert fields["intake_dir"]["unset"] is True and fields["intake_dir"]["set"] is False
    expected = deployment_view.as_dict(deployment_view.deployment_view(), paths_shown=True)
    assert {k: v for k, v in answer.items() if k != "operator_access"} == expected
    for client in (_app_client("http://192.0.2.10"),
                   _app_client(headers={"X-Forwarded-For": "203.0.113.9"})):
        hidden = client.get("/api/v1/settings/deployment")
        assert hidden.status_code == 200 and "canary" not in hidden.text
        assert str(tmp_path) not in hidden.text
        answer = hidden.json()
        assert answer["paths_shown"] is False
        fields = {field["key"]: field for field in answer["fields"]}
        assert fields["workspaces_root"]["set"] is True
        assert fields["workspaces_root"]["in_effect"] is None
        assert fields["workspaces_root"]["source"] == "saved"
        assert fields["registry"]["source"] == "environment"
        assert answer["settings_file"]["path"] is None


@pytest.mark.parametrize("place", ["Jane (MRN 1) ws", "srv/api/v1/Jane (MRN 1) ws"])
def test_the_open_status_routes_name_no_server_path_to_a_request_d8_does_not_allow(
        monkeypatch, tmp_path, place):
    """UI-13 (BACKLOG 53): a read-only request (one carrying
    ``X-Forwarded-For``, or not on loopback) read the pages' redaction around:
    ``GET /training/status`` answered the GPU lock's absolute path and
    ``GET /pipeline/status`` the served workspace's and checkpoint's. It gets
    each as "a server path" now, the answer's shape and every other value as
    they were; an operator's request gets the paths it acts on. A path that
    holds ``/api/v1/`` (the service's routes, which an answer keeps) is one
    path still: it was answered as "a server path/api/v1/Jane (MRN 1) ws/…"."""
    from src.api.main import app_state

    root = tmp_path / place
    root.mkdir(parents=True)
    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(root))
    snapshot = app_state.snapshot
    monkeypatch.setattr(app_state, "snapshot", lambda: {
        **snapshot(), "data_dir": str(root / "demo"),
        "checkpoint_path": str(root / "demo" / "runs" / "r" / "last.pt")})
    operator_mode(monkeypatch)
    lock = str(root / ".shepherd-gpu.lock")
    for read_only in (_app_client(headers={"X-Forwarded-For": "192.0.2.7"}),
                      _app_client("http://192.0.2.10")):
        training = read_only.get("/api/v1/training/status")
        pipeline = read_only.get("/api/v1/pipeline/status")
        assert training.status_code == pipeline.status_code == 200
        assert training.json()["gpu"]["lock"]["path"] == "a server path"
        assert training.json()["gpu"]["lock"]["configured"] is True
        assert pipeline.json()["current_data_dir"] == "a server path"
        assert pipeline.json()["current_checkpoint_path"] == "a server path"
        for answer in (training, pipeline):
            assert str(tmp_path) not in answer.text and "MRN" not in answer.text
    operator = _app_client()
    assert operator.get("/api/v1/training/status").json()["gpu"]["lock"]["path"] == lock
    status = operator.get("/api/v1/pipeline/status").json()
    assert status["current_data_dir"] == str(root / "demo")
    assert status["current_checkpoint_path"] == str(root / "demo" / "runs" / "r" / "last.pt")


#: Every open GET route that takes no path parameter (`test_every_open_read_
#: route_is_checked_for_server_paths` keeps the list whole): each is asked by
#: `test_an_open_read_route_names_no_server_path_to_a_request_d8_does_not_allow`.
OPEN_READ_ROUTES = (
    "/", "/health", "/ready", "/manifest.json",
    "/.well-known/appspecific/com.chrome.devtools.json",
    "/api/v1/workspaces", "/api/v1/cohorts", "/api/v1/training/status",
    "/api/v1/training/metrics", "/api/v1/pipeline/status", "/api/v1/evaluations/loaded-model",
    "/api/v1/hpo/search", "/api/v1/system/resources", "/api/v1/system/runtime",
    "/api/v1/system/operator-access", "/api/v1/settings/deployment",
)


def _named_server_paths(tmp_path: Path, monkeypatch) -> Path:
    """A workspaces root and a registry, each named like a patient, whose
    listings' reasons name server paths: a workspace whose
    ``split_manifest.json`` is not JSON, one with none, one that is a link
    outside the root; a version whose ``cohort.json`` is not JSON, one with
    none. The root's own name ends a clause in a reason ("… outside the
    workspaces root …/Jane (MRN 1) ws, so …"). The service reads both (mode
    M1)."""
    base = tmp_path / "site"
    root, registry = base / "Jane (MRN 1) ws", base / "Jane (MRN 1) registry"
    outside = base / "Jane (MRN 2) elsewhere" / "target"
    (root / "broken").mkdir(parents=True)
    (root / "broken" / "split_manifest.json").write_text("{not json", encoding="utf-8")
    (root / "empty").mkdir()
    outside.mkdir(parents=True)
    (root / "linked").symlink_to(outside)
    (registry / "versions" / "bad-json").mkdir(parents=True)
    (registry / "versions" / "bad-json" / "cohort.json").write_text("{nope", encoding="utf-8")
    (registry / "versions" / "no-manifest").mkdir()
    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(root))
    monkeypatch.setenv("SHEPHERD_REGISTRY", str(registry))
    operator_mode(monkeypatch)
    return base


def test_every_open_read_route_is_checked_for_server_paths():
    """`OPEN_READ_ROUTES` is every open GET route with no path parameter, so a
    new one is asked by the test below as it is added."""
    from fastapi.routing import APIRoute

    from src.api.main import app

    found = {route.path for route in app.routes
             if isinstance(route, APIRoute) and "GET" in route.methods
             and not route.dependencies and "{" not in route.path}
    assert found == set(OPEN_READ_ROUTES)


@pytest.mark.parametrize("path", OPEN_READ_ROUTES)
def test_an_open_read_route_names_no_server_path_to_a_request_d8_does_not_allow(
        monkeypatch, tmp_path, path):
    """BACKLOG 53's leftover (UI-13, B53): ``GET /workspaces`` and ``GET
    /cohorts`` answered a request D8 does not allow (``X-Forwarded-For``, or
    not on loopback) each entry's reason as it was read, with the server path
    it checked: "…/Jane (MRN 1) ws/broken/split_manifest.json is not UTF-8
    JSON …", "linked resolves to …/target, outside the workspaces root
    …/Jane (MRN 1) ws, so …", "…/versions/no-manifest has no cohort.json".
    Every open read route now answers such a request with no part of either
    location: each reason keeps its words with "a server path" in place of
    the path (the one redaction, `answer_for`), the root's own name whole
    where it ends a clause (the pattern alone ends a path at its last part's
    space, and "(MRN 1) ws" was left). An operator's request still gets the
    lists' paths, which it acts on."""
    base = _named_server_paths(tmp_path, monkeypatch)
    for read_only in (_app_client(headers={"X-Forwarded-For": "192.0.2.7"}),
                      _app_client("http://192.0.2.10")):
        answer = read_only.get(path)
        assert str(tmp_path) not in answer.text and "MRN" not in answer.text, answer.text
        if path == "/api/v1/workspaces":
            rows = {row["name"]: row for row in answer.json()["workspaces"]}
            assert set(rows) == {"broken", "empty", "linked"}
            assert rows["broken"]["not_trainable"].startswith("a server path is not UTF-8 JSON")
            assert rows["linked"]["not_trainable"] == (
                "linked resolves to a server path, outside the workspaces root a server "
                "path, so it is not in the server's one workspace namespace")
        if path == "/api/v1/cohorts":
            versions = {v["label"]: v["problem"] for v in answer.json()["versions"]}
            assert versions["no-manifest"].startswith("a server path has no cohort.json")
            assert versions["bad-json"].startswith("a server path is not UTF-8 JSON")
    if path in ("/api/v1/workspaces", "/api/v1/cohorts"):
        assert str(base) in _app_client().get(path).text


def test_an_open_answer_keeps_a_route_its_reason_names_and_no_part_of_a_path():
    """`answer_for` keeps this service's routes a reason names ("… or POST
    /api/v1/pipeline/reload"); a server path that holds ``/api/v1/`` is not
    one: it went as "a server path/api/v1/Jane Doe MRN 1/runs/x", in a text,
    in quotes and in an object's key."""
    from starlette.requests import Request

    from src.api.operator_access import answer_for

    read_only = Request(http_scope(headers=[("X-Forwarded-For", "192.0.2.7")]))
    answer = {
        "reason": "Load one with POST /api/v1/pipeline/reload, or stop via "
                  "(POST /api/v1/pipeline/stop).",
        "run_dir": "/srv/clinic/api/v1/Jane Doe MRN 1/runs/x",
        "problem": "[Errno 13] Permission denied: '/srv/clinic/api/v1/Jane Doe MRN 1/x.json'",
        "/srv/clinic/api/v1/Jane Doe MRN 1/runs/x": 1,
    }
    assert answer_for(read_only, answer) == {
        "reason": "Load one with POST /api/v1/pipeline/reload, or stop via "
                  "(POST /api/v1/pipeline/stop).",
        "run_dir": "a server path",
        "problem": "[Errno 13] Permission denied: 'a server path'",
        "a server path": 1,
    }


@pytest.mark.parametrize("value", ["workspaces", ".", "data"])
def test_a_refused_relative_location_leaves_an_open_answers_keys_and_words(
        monkeypatch, value):
    """T06-D1 review: a data location set to a relative value is refused, and
    its refusal is what a remote reader needs. `_data_locations` took the raw
    text as a hidden server directory and replaced it everywhere, an object's
    key too: ``GET /workspaces`` answered ``{"a server path": [], "problem":
    "The a server path folder … the a server path root 'a server path' is not
    an absolute path …"}``, and with ``.`` every ". " read "a server path". A
    relative value names no server directory: a request D8 does not allow
    gets the operator's answer, keys and words whole."""
    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", value)
    monkeypatch.setenv("SHEPHERD_REGISTRY", value)
    operator_mode(monkeypatch)
    operator = _app_client()
    expected = {path: operator.get(path).json()
                for path in ("/api/v1/workspaces", "/api/v1/cohorts", "/api/v1/training/status")}
    assert expected["/api/v1/workspaces"]["workspaces"] == []
    assert f"the workspaces root '{value}' is not an absolute path. It holds the workspaces," \
        in expected["/api/v1/workspaces"]["problem"]
    assert f"the registry '{value}' is not an absolute path. It holds patient-level data," \
        in expected["/api/v1/cohorts"]["problem"]
    for read_only in (_app_client(headers={"X-Forwarded-For": "192.0.2.7"}),
                      _app_client("http://192.0.2.10")):
        for path in ("/api/v1/workspaces", "/api/v1/cohorts"):
            answer = read_only.get(path)
            assert answer.json() == expected[path], answer.text
            assert "a server path" not in answer.text
        lock = read_only.get("/api/v1/training/status").json()["gpu"]["lock"]
        assert lock == expected["/api/v1/training/status"]["gpu"]["lock"]


def test_an_open_answer_hides_each_evidence_folder_and_never_a_root_s_slashes(
        monkeypatch, tmp_path):
    """The same review: the evidence folders' environment text was one hidden
    "directory", ``/a/Jane Doe ev:/b``, which no answer holds, so a refusal
    naming ``/a/Jane Doe ev`` kept "Doe ev" (the pattern ends a path at its
    last part's space); each entry is one now, as its reader splits it. A
    location set to ``/`` (absolute, and accepted) took every ``/`` of an
    answer: ``scripts/build_knowledge_graph.py`` read "scriptsa server path
    …". A filesystem root is no hidden directory; the pattern still replaces
    every absolute path."""
    from starlette.requests import Request

    from src.api.operator_access import answer_for
    from src.config import server_settings

    missing = tmp_path / "Jane Doe ev"
    monkeypatch.setenv("SHEPHERD_TRAINING_EVIDENCE_DIRS",
                       f"{missing}{os.pathsep}{tmp_path / 'other'}")
    monkeypatch.setenv("SHEPHERD_REGISTRY", "/")
    read_only = Request(http_scope(headers=[("X-Forwarded-For", "192.0.2.7")]))
    problem = server_settings.training_evidence_dirs().problem
    assert f"evidence directory 1 {missing} does not exist" in problem
    words = {"reason": "Rebuild it with scripts/build_knowledge_graph.py, then POST "
                       "/api/v1/pipeline/reload (train/val).",
             "train/val": "/srv/x y/z.json"}
    answer = answer_for(read_only, {"problem": problem, **words})
    assert answer["problem"] == problem.replace(str(missing), "a server path")
    assert answer["reason"] == words["reason"]
    assert answer["train/val"] == "a server path"


# --------------------------------------------------------------------------- the dashboard
#: Every state-changing Gradio handler, by module and name. Each takes a
#: positional `gr.Request` (the one way Gradio passes it) and calls the helper.
GATED_HANDLERS = {
    # Diagnosis: Change model… and Stop inference's two steps (the ops round's
    # A3b; the confirmed one calls the one stop, `run_stop`, in process).
    "src.webui.components.diagnosis_panel": ("_on_change_model", "_on_stop_inference_request",
                                             "_on_stop_inference"),
    "src.webui.components.runtime_settings": ("_on_restart_request", "_on_restart", "_on_apply",
                                               "_on_stop_service_request", "_on_stop_service"),
    # Settings › Data locations (UI-06): Check reads a server folder, the
    # others write the saved settings or create a folder.
    "src.webui.components.data_locations": ("_on_check", "_on_save", "_on_create",
                                            "_on_apply_saved", "_on_replace_unreadable"),
    "src.webui.components.training_console": (
        "_on_start", "_on_stop", "_on_resume", "_on_check_continue", "_refresh_checkpoints",
        "_save_training_config", "_on_stop_request", "_on_continue_open"),
    # The Fine-tune page: its base list opens every checkpoint; its Stop is
    # the Training page's stop logic, behind handlers of its own.
    "src.webui.components.finetune_page": ("_on_finetune_bases", "_on_finetune_start",
                                            "_on_finetune_stop_request", "_on_finetune_stop"),
    # Models › Results (research comparison Stage 8b): reading the results opens
    # every workspace's checkpoints (C3), so listing, showing, comparing and
    # exporting them are gated alike.
    "src.webui.components.results_segment": ("_on_results_open", "_on_results_read",
                                              "_on_results_shown", "_on_results_compare",
                                              "_on_results_export"),
    # Datasets › Evaluation data (the Datasets round's T05): the import form opens over the
    # import folder (patient-level data), a KG edge set's checkpoints are listed (every
    # checkpoint opened, for a kind chosen and for a workspace chosen with the form open),
    # and Preview and Import read and write the registry. (A case file sent from this
    # computer, taken by `_on_sent` and removed by `_on_close`, left with the browser upload
    # on 2026-12-02: Close acts on nothing on the server now.)
    "src.webui.components.evaluation_import": ("_on_import_open", "_on_kind",
                                               "_on_form_workspace", "_on_run",
                                               "_on_preview", "_on_import"),
    # Datasets › Sources (the Datasets round's T06): a tick of the next batch, Get or Retry
    # (a data job), Cancel download (the exact job drawn), Check and Change source… (a
    # details button), Add (an import-folder pick), and Save (the source URLs, the one
    # settings writer). (A file sent from this computer, `_on_sent`, stage G4, left with the
    # browser upload on 2026-12-02.)
    "src.webui.components.sources_view": ("_on_tick", "_on_get", "_on_cancel",
                                          "_on_details_act", "_on_add", "_on_save_source"),
    # Datasets › Workspaces' build (stage G2): New workspace… (it reads the source store),
    # a field's check (the build service's one check), Build workspace or Build again (a
    # data job) and Cancel build (the exact job drawn).
    "src.webui.components.build_form": ("_on_new", "_on_field", "_on_build", "_on_cancel"),
}


def _gated():
    import importlib

    for module_name, names in GATED_HANDLERS.items():
        module = importlib.import_module(module_name)
        for name in names:
            yield module, name, getattr(module, name)


def test_every_gated_handler_takes_a_positional_gradio_request():
    import gradio as gr
    import typing

    for module, name, fn in _gated():
        hints = typing.get_type_hints(fn)
        positional = [p for p in inspect.signature(fn).parameters.values()
                      if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
        assert [p.name for p in positional if hints.get(p.name) is gr.Request] == ["request"], name
        assert "operator_access(request)" in inspect.getsource(fn), name


def test_no_gated_handler_calls_the_api_over_http():
    """In process, never `_self_request`: the API would judge a loopback
    self-call as local whoever clicked (D8). Diagnosis reloads through the
    shared Load (`model_list`, UI-A's own tests) and writes no configuration:
    its page calls neither route nor writer."""
    from src.webui.components import diagnosis_card
    from src.webui.components import diagnosis_panel as dp

    for name in ("_on_change_model", "open_change"):
        source = inspect.getsource(getattr(dp, name))
        assert "_self_request" not in source and "/pipeline/reload" not in source, name
    for module in (dp, diagnosis_card):
        source = inspect.getsource(module)
        for forbidden in ("run_reload(", '"/api/v1/pipeline/reload'):
            assert forbidden not in source, (module.__name__, forbidden)


@pytest.fixture(scope="module")
def dashboard_app():
    """The dashboard mounted as the service mounts it (`mount_dashboard`), on a
    parent app with the service's own middleware, CORS included, copied from
    `src.api.main.app` in its order.

    Not `src.api.main.app` itself: when a test process happens to import
    `src.webui` before `src.api.main`, the service's mount fails at import
    (`tests/unit/test_dashboard_mount.py` says why) and that app has no /ui.
    The handlers, the helper and the services are the real ones."""
    from fastapi import FastAPI

    from src.api.main import app as service
    from src.webui.app import mount_dashboard

    parent = FastAPI()
    for middleware in reversed(service.user_middleware):
        parent.add_middleware(middleware.cls, *middleware.args, **middleware.kwargs)
    mount_dashboard(parent, "/ui")
    return parent


def _dashboard_client(app, base_url=OPERATOR_BASE_URL, **kwargs):
    from fastapi.testclient import TestClient

    return TestClient(app, base_url=base_url, **kwargs)


class _Dashboard:
    """The dashboard driven through Gradio's own HTTP API
    (`/ui/gradio_api/call/<api_name>`), as a script or `gradio_client` calls
    an event."""

    def __init__(self, client, app):
        self.client = client
        self.blocks = next(route.app.get_blocks() for route in app.routes
                           if getattr(route, "path", "") == "/ui")

    def api_name(self, fn) -> str:
        names = [d.api_name for d in self.blocks.fns.values()
                 if getattr(d.fn, "__wrapped__", d.fn) is fn]
        assert names, fn
        return names[0]

    def call(self, fn, data=None):
        dependency = next(d for d in self.blocks.fns.values()
                          if d.api_name == self.api_name(fn))
        if data is None:
            data = [getattr(block, "value", None) for block in dependency.inputs]
        name = self.api_name(fn)
        started = self.client.post(f"/ui/gradio_api/call/{name}", json={"data": data})
        assert started.status_code == 200, started.text
        stream = self.client.get(f"/ui/gradio_api/call/{name}/{started.json()['event_id']}")
        events = [line for line in stream.text.splitlines() if line.startswith(("event:", "data:"))]
        assert "event: complete" in events, stream.text
        return json.loads(events[events.index("event: complete") + 1][len("data:"):])


@pytest.fixture
def spies(monkeypatch, tmp_path):
    """Every service a gated handler reaches, replaced by a recorder, and the
    files they write pointed into tmp_path."""
    from src.api.routes import pipeline
    from src.api.services.training_manager import training_manager
    from src.webui.components import diagnosis_panel as dp
    from src.webui.components import runtime_settings as rs
    from src.webui.components import training_console as tc

    reached = []

    def recorder(name, answer):
        def record(*args, **kwargs):
            reached.append(name)
            return answer
        return record

    monkeypatch.setattr(pipeline, "run_reload", recorder("reload", pipeline._refused("spy", {})))
    monkeypatch.setattr(pipeline, "run_stop", recorder("stop", pipeline.PipelineStopResponse(
        success=False, released=False, message="spy",
        status=pipeline.PipelineStatusResponse(initialized=False))))
    monkeypatch.setattr(dp, "_self_request",
                        lambda *a, **k: pytest.fail("a gated handler called the API over HTTP"))
    monkeypatch.setattr(rs, "restart_backend", recorder("restart", {"success": False,
                                                                    "error": "spy"}))
    # A saved allocator waits for a restart (`restart_applies`), so the
    # confirmed restart, which checks that again, reaches the backend.
    monkeypatch.setattr(rs, "restart_applies", lambda env, settings: True)
    monkeypatch.setattr(rs, "save_runtime_settings", recorder("save_runtime_settings", None))
    monkeypatch.setattr(rs, "stop_backend", recorder("stop_service", {"success": False,
                                                                      "error": "spy"}))
    from src.api.services import data_locations as locations
    from src.webui.components import data_locations as dl

    monkeypatch.setattr(dl, "check_words", recorder("check", "spy"))
    monkeypatch.setattr(dl, "create_folder", recorder("create_folder", (None, "spy")))
    monkeypatch.setattr(locations, "save_and_apply", recorder("save_and_apply", locations.SaveAndApply(
        locations.SaveOutcome(False, "spy"), None)))
    monkeypatch.setattr(locations, "apply_saved", recorder("apply_saved", locations.ApplyOutcome(
        False, False, "spy")))
    monkeypatch.setattr(locations, "replace_unreadable", recorder(
        "replace_unreadable", locations.RepairOutcome(False, "spy")))
    monkeypatch.setattr(training_manager, "start_training",
                        recorder("start_training", {"success": False, "error": "spy"}))
    monkeypatch.setattr(training_manager, "start_finetune",
                        recorder("start_finetune", {"success": False, "error": "spy"}))
    monkeypatch.setattr(training_manager, "stop_training",
                        recorder("stop_training", {"success": False, "error": "spy"}))
    monkeypatch.setattr(training_manager, "get_checkpoints", recorder("get_checkpoints", []))
    from src.api.services import server_lists

    monkeypatch.setattr(server_lists, "list_checkpoints",
                        recorder("list_checkpoints", server_lists.Listing(())))
    from src.api.services import results

    monkeypatch.setattr(results, "query", recorder("results_query", []))
    monkeypatch.setattr(training_manager, "latest_snapshot", recorder("latest_snapshot", None))
    # A training job runs (a read, not a service: Stop's confirmation is
    # asked for the job running now), a Fine-tune child: the Fine-tune card's
    # Stop reaches a running child only (`finetune_page.running_child`).
    monkeypatch.setattr(training_manager, "get_status",
                        lambda: {"status": "running", "job_id": "spy-job",
                                 "finetune": {"children": [{"task": "disease",
                                                            "status": "running",
                                                            "job_id": "spy-job"}]}})
    monkeypatch.setattr(training_manager, "preview_continuation",
                        recorder("preview_continuation", {"ok": False, "reason": "spy"}))
    monkeypatch.setattr(tc, "TRAINING_CONFIG_FILE", tmp_path / "training.json")
    monkeypatch.setattr(tc.gr, "Warning",
                        lambda message, **k: reached.append(f"warning: {message}"))
    return reached


def _dashboard_calls():
    from src.webui.components import data_locations as dl
    from src.webui.components import diagnosis_panel as dp
    from src.webui.components import finetune_page as fp
    from src.webui.components import results_segment as results
    from src.webui.components import runtime_settings as rs
    from src.webui.components import training_console as tc

    path = tc.CONTINUE_FROM_PATH
    branch = [tc.form_value(tc._branch_field_value(name)) for name in tc.BRANCH_FIELDS]
    finetune = [tc.form_value(fp.built_values()[name]) for name in fp.FINETUNE_FIELDS]
    every = ["all"] * 4
    # The Training page's handlers take the session's state (its run-bar
    # workspace, the drawer, the parent list): a fresh API session has no
    # dataset selected, so Start, Continue…, Check checkpoint, Continue
    # Training and the parent list stop before their service when allowed (no
    # service, `None`), and say so; refused, they say "Refused" as the others
    # do. A typed path only locates a checkpoint the session's run-bar
    # workspace lists (D8, 2026-10-19), and a State is the session's, never
    # what a client posts, so a direct call opens no typed file at all
    # (test_training_console_resume.py checks a listed one is previewed).
    return [
        (dp._on_change_model, [], None),
        # A fresh API session's card has read nothing and its Stop inference
        # asked for no model, so allowed, both stop before the stop and say so.
        (dp._on_stop_inference_request, [{}], None),
        (dp._on_stop_inference, [None], None),
        # Restart Backend: the question reads the job state and the saved
        # allocator and asks the backend nothing; the confirmed restart asks it.
        (rs._on_restart_request, [], None),
        (rs._on_restart, [], "restart"),
        (rs._on_apply, ["cuda_async", False], "save_runtime_settings"),
        # Stop service: the question reads the job state (a job runs here, so
        # it asks nothing); the confirmed stop asks the backend.
        (rs._on_stop_service_request, [], None),
        (rs._on_stop_service, [], "stop_service"),
        # Settings › Data locations: each act reaches its one service.
        (dl._on_check, ["workspaces_root", "/srv/x"], "check"),
        (dl._on_save, ["workspaces_root", "/srv/x"], "save_and_apply"),
        (dl._on_create, ["registry"], "create_folder"),
        (dl._on_apply_saved, [], "apply_saved"),
        (dl._on_replace_unreadable, [], "replace_unreadable"),
        (tc._on_start, None, None),
        (tc._on_stop, [{}], "stop_training"),
        (tc._on_stop_request, [{}], None),                 # asks, reading nothing
        (tc._on_continue_open, [{}, {}], None),
        (tc._refresh_checkpoints, [{}, {}, None], None),
        # The Continue drawer's Check and start take its operation and, after
        # what continuing takes, the Branch fields' record and values.
        (tc._on_check_continue, [tc.CONTINUE, path, None, "/srv/x.pt", "cpu", None, None,
                                 {"name": "ws"}, {}, {}, [], *branch], None),
        (tc._on_resume, [None, None, tc.CONTINUE, {}, "", "cpu", path, None, "/srv/x.pt", None,
                         None, {}, {}, [], *branch], None),
        # Fine-tune: a fresh session has no dataset, so the base list and
        # Start stop before their service when allowed.
        (fp._on_finetune_bases, [{}, None], None),
        (fp._on_finetune_start, [None, None, {}, {}, None, [], "cpu", "", [], *finetune], None),
        (fp._on_finetune_stop_request, [{}], None),         # asks, reading nothing
        (fp._on_finetune_stop, [{}], "stop_training"),
        # Models › Results: opening the segment and ↻ read the results; the
        # others show, compare or export what was read, reading nothing.
        (results._on_results_open, [results.RESULTS, dict(results.EMPTY_STATE), {}, None,
                                    results.WORKSPACE, *every, [], True], "results_query"),
        (results._on_results_read, [{}, None, results.WORKSPACE, *every, True],
         "results_query"),
        (results._on_results_shown, [results.RESULTS, dict(results.EMPTY_STATE), {}, None,
                                     results.WORKSPACE, *every, [], True], None),
        (results._on_results_compare, [dict(results.EMPTY_STATE), [], True], None),
        (results._on_results_export, [dict(results.EMPTY_STATE), {}, None, results.WORKSPACE,
                                      [], results.SHOWN, "csv"], None),
    ]


@pytest.mark.parametrize("mode, base_url, headers", [
    (None, OPERATOR_BASE_URL, {}),
    ("M1", "http://192.0.2.10", {}),
    ("M1", OPERATOR_BASE_URL, {"X-Forwarded-For": "203.0.113.9"}),
    ("M1", OPERATOR_BASE_URL, {"Origin": "https://evil.example"}),
    ("M1", OPERATOR_BASE_URL, {"Sec-Fetch-Site": "cross-site"}),
], ids=["mode-unset", "lan", "forwarded", "foreign-origin", "cross-site"])
def test_a_direct_call_to_a_gated_event_meets_the_same_refusal(
        dashboard_app, spies, monkeypatch, tmp_path, mode, base_url, headers):
    """Every gated event, called through Gradio's HTTP API: refused, its
    outputs say why, and no service it would reach is touched."""
    if mode is not None:
        monkeypatch.setenv("SHEPHERD_DEPLOYMENT_MODE", mode)
    with _dashboard_client(dashboard_app, base_url, headers=headers) as client:
        dashboard = _Dashboard(client, dashboard_app)
        for fn, data, _service in _dashboard_calls():
            outputs = dashboard.call(fn, data)
            said = json.dumps(outputs, ensure_ascii=False)
            if fn.__name__ in ("_refresh_checkpoints", "_on_finetune_bases"):
                # A list cannot hold a sentence: it is emptied, and the
                # refusal is the note beside it.
                assert {"__type__": "update", "choices": [], "value": None} in outputs
            if fn.__name__ == "_on_finetune_bases":
                # Its note is the reason beside its locked Refresh, in the
                # gated-button rule's words (`chips.operator_only`).
                assert OPERATOR_ONLY in said and LOCK in said, fn.__name__
                continue
            assert "Refused: " in said, fn.__name__
    assert spies == [], "a refused event reached a service"
    assert not (tmp_path / "training.json").exists()


def test_a_direct_call_from_an_operator_on_loopback_reaches_each_service(
        dashboard_app, spies, monkeypatch, tmp_path):
    operator_mode(monkeypatch)
    with _dashboard_client(dashboard_app) as client:
        dashboard = _Dashboard(client, dashboard_app)
        for fn, data, service in _dashboard_calls():
            before = list(spies)
            outputs = dashboard.call(fn, data)
            assert "Refused: " not in json.dumps(outputs, ensure_ascii=False), fn.__name__
            if service is not None:
                reached = [name for name in spies[len(before):]
                           if not name.startswith("warning: ")]
                assert reached == [service], fn.__name__
            else:
                assert spies[len(before):] == [], fn.__name__


def test_a_read_only_fine_tune_poll_never_lists_checkpoints(spies, monkeypatch):
    """The Fine-tune job card reads a child's products (its run's saved files)
    for an operator only: a read-only request's poll draws the card from the
    job runner's status alone, never opening a checkpoint, and says the
    products are an operator control. An operator's poll reads them once
    the child has ended."""
    from src.api.services.training_manager import training_manager
    from src.webui.components import finetune_page as fp
    from src.webui.components import training_console as tc
    from tests.fixtures.operator_access import gradio_request

    ended = {"status": "completed", "job_id": "j", "gpu": {},
             "finetune": {"parent": "/w/runs/gatv2/r/checkpoints/last.pt",
                          "parent_sha256": "b" * 64, "tasks": ["disease"], "cancelled": False,
                          "children": [{"task": "disease", "status": "completed", "job_id": "j",
                                        "run_dir": "/w/runs/gatv2/c", "error": None}]}}
    monkeypatch.setattr(training_manager, "get_status", lambda: ended)
    monkeypatch.setattr(tc, "workspace_of_run", lambda run_dir: "w")
    monkeypatch.setattr(tc, "gpu_view", lambda *a, **k: None)
    # The poll's last output is the page's job marks (LR4 P1: Fine-tune's children on
    # `notify.away_notices`), the session's record just before it.
    card, *_rest, cache, _marks = fp._poll(fp.PAGE, {}, {}, gradio_request())
    # The shared lock line (`renderers.phrase_line`; LR4 P1 retired the hand-built lock lines):
    # the lock, "Not shown:" and D8's phrase.
    assert spies == [] and "Not shown: " in card and 'data-why="d8"' in card and LOCK in card
    assert cache.get("products") is None
    operator_mode(monkeypatch)
    card, *_rest, cache, _marks = fp._poll(fp.PAGE, {}, {}, gradio_request())
    assert spies == ["list_checkpoints"] and "selection not recorded in its saved files" in card
    # Read once per child ending: the next tick takes the session's record.
    fp._poll(fp.PAGE, {}, cache, gradio_request())
    assert spies == ["list_checkpoints"]


# --------------------------------------------------------------------------- CORS and uploads
@pytest.mark.parametrize("base_url", [OPERATOR_BASE_URL, "http://192.0.2.10:8264"],
                         ids=["loopback-host", "lan-host"])
def test_no_cross_origin_browser_access_is_granted(dashboard_app, base_url, monkeypatch,
                                                   tmp_path):
    """No Access-Control-Allow-Origin for another origin, on /api, on the
    dashboard's config, on `file=` and on the dashboard's download route
    (`exports.ROUTES`, OPS-C-R4), whatever Host; preflights refused. The
    request itself still reaches the server, which is why D8, not CORS, guards
    the operator controls."""
    foreign = {"Origin": "https://evil.example"}
    preflight_headers = {**foreign, "Access-Control-Request-Method": "POST",
                         "Access-Control-Request-Headers": "content-type"}
    with _app_client(base_url) as api:
        response = api.get("/api/v1/workspaces", headers=foreign)
        assert response.status_code == 200
        assert "access-control-allow-origin" not in response.headers
        preflight = api.options("/api/v1/pipeline/reload", headers=preflight_headers)
        assert preflight.status_code == 400
        assert "access-control-allow-origin" not in preflight.headers
    with _dashboard_client(dashboard_app, base_url) as client:
        # A real file= download: a file in Gradio's own temporary directory,
        # which Gradio's file route serves. (The dashboard's exports are
        # served by its own download route since OPS-C-R4, below; the
        # Training page's Export CSV is saved by the browser from a server
        # function since M5-2, with no file on the server.)
        import gradio.utils

        from src.webui import exports

        (tmp_path / "downloads").mkdir()
        monkeypatch.setattr(exports, "_EXPORT_DIR", tmp_path / "downloads")
        link = exports.offer(exports.write_new("cors-probe", "csv", "rank,gene\n1,SCN1A\n"))

        folder = Path(gradio.utils.get_upload_folder())
        folder.mkdir(parents=True, exist_ok=True)
        import uuid

        exported = folder / f"cors-probe-{uuid.uuid4().hex}.csv"
        exported.write_text("epoch,split,total\n1,train,1.5\n")
        path = f"/ui/gradio_api/file={exported}"
        for url in ("/ui/config", path, f"/ui/{link}"):
            response = client.get(url, headers=foreign)
            assert response.status_code == 200, url
            assert "access-control-allow-origin" not in response.headers, url
            assert "access-control-allow-credentials" not in response.headers, url
        # The upload route is refused in front of CORS (403), preflight or not.
        for url, refused in (("/ui/gradio_api/queue/join", 400), ("/ui/gradio_api/upload", 403)):
            preflight = client.options(url, headers=preflight_headers)
            assert preflight.status_code == refused, url
            assert "access-control-allow-origin" not in preflight.headers, url
        same = client.get("/ui/config", headers={"Origin": base_url})
        assert same.status_code == 200


def test_the_parent_cors_middleware_is_the_class_gradio_defers_to():
    """Gradio stands down only for `CORSMiddleware` itself
    (`middleware.cls is CORSMiddleware`); a subclass leaves Gradio reflecting
    any origin on a LAN Host."""
    from fastapi.middleware.cors import CORSMiddleware

    from src.api.main import app

    (cors,) = [m for m in app.user_middleware if issubclass(m.cls, CORSMiddleware)]
    assert cors.cls is CORSMiddleware
    assert cors.kwargs == {"allow_origins": []}


@pytest.mark.parametrize("headers", [{"Origin": "https://evil.example"}, {}],
                         ids=["cross-origin", "same-origin"])
def test_the_upload_route_is_refused_whoever_posts(dashboard_app, headers):
    """The server takes no file from a browser (the owner's rule of 2026-12-01; its own
    receiver, ``POST /api/v1/uploads/{kind}``, was retired on 2026-12-02), and another
    site's page can post a multipart body to Gradio's upload route with no preflight, up
    to 1000 files a request: the route
    and its progress stream are refused in front of the mount, whatever the
    origin (`test_dashboard_mount.py` checks nothing is written). The per-file
    limit stays as a second line of defence."""
    from src.api.middleware.gradio_routes import REFUSALS
    from src.webui.app import MAX_UPLOAD_SIZE, mount_options

    assert mount_options()["max_file_size"] == MAX_UPLOAD_SIZE == "1mb"
    files = [("files", (f"f{i}.txt", b"x" * 1024, "text/plain")) for i in range(20)]
    with _dashboard_client(dashboard_app, headers=headers) as client:
        uploaded = client.post("/ui/gradio_api/upload", files=files)
        progress = client.get("/ui/gradio_api/upload_progress", params={"upload_id": "x"})
    assert uploaded.status_code == 403 and uploaded.text == REFUSALS["upload"]
    assert progress.status_code == 403
