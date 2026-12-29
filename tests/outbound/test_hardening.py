"""More outbound URL safety tests: pinning canaries, callers that must use the
check, redirect header rules, logging, allowlist parsing, total timeout and
body cap. Shares the fake resolver and local servers of tests/test_outbound.py.
All offline; servers bind 127.0.0.1 only.
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import socket
import threading
import time

import pytest
import requests

from agentic import outbound
from agentic.agent.hooks import HookConfig, run_hooks
from agentic.mcp.client import McpError, call_mcp_tool, discover_mcp_tools
from agentic.outbound import (
    OUTBOUND_ALLOW_ENV,
    REFUSED_URL_MESSAGE,
    SSRFError,
    check_url,
    safe_request,
)
from agentic.workflow.block import BlockInput
from agentic.workflow.blocks.api_call import APICallBlock
from tests.test_outbound import FakeDNS, _paths, _url


@pytest.fixture
def no_socket_connect(monkeypatch):
    """Fail on ANY outgoing socket connect, pinned or not (process-wide)."""
    attempts: list = []

    def refuse(self, address):
        attempts.append(address)
        raise AssertionError(f"unexpected socket connect to {address}")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    return attempts


def _run_async(coro):
    # Not asyncio.run(): it leaves no current event loop behind, which breaks
    # later tests in the suite that call asyncio.get_event_loop().
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def _refusals(caplog) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == "agentic.outbound" and "Outbound URL refused" in r.getMessage()
    ]


# ---------------------------------------------------------------------------
# Pinning is on the request path, for http and https
# ---------------------------------------------------------------------------


def test_https_dns_rebinding_cannot_reach_second_answer(dns, tls_server, monkeypatch):
    monkeypatch.setenv(OUTBOUND_ALLOW_ENV, "127.0.0.1/32")
    srv, cert = tls_server("secure.test")
    dns.add_sequence("secure.test", ["127.0.0.1"], ["10.0.0.1"], ["10.0.0.1"])
    url = f"https://secure.test:{srv.server_address[1]}/echo"
    resp = safe_request("GET", url, verify=cert, timeout=5)
    assert resp.status_code == 200
    assert dns.count("secure.test") == 1


@pytest.mark.parametrize("scheme", ["http", "https"])
def test_pinned_connection_classes_are_on_the_request_path(dns, monkeypatch, scheme):
    """Canary for a urllib3/requests upgrade: the socket must be opened by
    outbound._open_socket and urllib3's own resolve-and-connect must not run."""
    import urllib3.util.connection as u3c

    def poisoned(*a, **k):
        raise AssertionError("urllib3 resolved and connected by itself: pin is off")

    monkeypatch.setattr(u3c, "create_connection", poisoned)
    monkeypatch.setattr("urllib3.connection.connection.create_connection", poisoned)
    dns.add_sequence("pin.test", ["8.8.8.8"], ["127.0.0.1"])
    seen = []

    def record(conn, family, sockaddr):
        seen.append((type(conn).__name__, sockaddr[0], sockaddr[1]))
        raise OSError("offline test")

    monkeypatch.setattr(outbound, "_open_socket", record)
    with pytest.raises(requests.ConnectionError):
        safe_request("GET", f"{scheme}://pin.test/", timeout=1)
    port = 443 if scheme == "https" else 80
    cls = "PinnedHTTPSConnection" if scheme == "https" else "PinnedHTTPConnection"
    assert seen == [(cls, "8.8.8.8", port)]
    assert dns.count("pin.test") == 1


def test_self_check_passes_with_the_installed_urllib3():
    assert outbound._PINNING_WORKS is True
    assert outbound._urllib3_pinning_works() is True


def test_self_check_fails_when_urllib3_ignores_the_pinned_connection(monkeypatch):
    from urllib3.connection import HTTPConnection, HTTPSConnection
    from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool

    def unpinned(target, deadline=None):
        class PinnedHTTPConnection(HTTPConnection):
            _agentic_target = target

        class PinnedHTTPSConnection(HTTPSConnection):
            _agentic_target = target

        class P1(HTTPConnectionPool):
            ConnectionCls = PinnedHTTPConnection

        class P2(HTTPSConnectionPool):
            ConnectionCls = PinnedHTTPSConnection

        return {"http": P1, "https": P2}

    # A urllib3 whose connect() no longer calls _new_conn behaves like these
    # classes, which leave urllib3's own _new_conn in place.
    monkeypatch.setattr(outbound, "_pinned_pool_classes", unpinned)
    monkeypatch.setattr(
        "urllib3.util.connection.create_connection",
        lambda *a, **k: (_ for _ in ()).throw(OSError("would connect")),
    )
    assert outbound._urllib3_pinning_works() is False


def test_self_check_fails_when_the_pool_class_map_is_not_read(monkeypatch):
    from urllib3 import poolmanager

    monkeypatch.setattr(
        poolmanager.PoolManager,
        "_new_pool",
        lambda self, scheme, host, port, request_context=None: (
            poolmanager.pool_classes_by_scheme[scheme](host, port)
        ),
    )
    assert outbound._urllib3_pinning_works() is False


def test_failed_self_check_refuses_every_request(dns, monkeypatch, no_socket_connect):
    dns.add("public.test", "8.8.8.8")
    monkeypatch.setattr(outbound, "_PINNING_WORKS", False)
    with pytest.raises(SSRFError):
        safe_request("GET", "http://public.test/", timeout=1)
    assert no_socket_connect == []


def test_httpx_self_check_passes_with_the_installed_httpx():
    outbound._httpx_pinning_works.cache_clear()
    assert outbound._httpx_pinning_works() is True


# ---------------------------------------------------------------------------
# Callers: the refusal is the guard's, and nothing connects
# ---------------------------------------------------------------------------


def test_mcp_client_refusal_is_the_guard(dns, no_socket_connect):
    dns.add("mcp.test", "10.0.0.7")
    with pytest.raises(McpError) as exc:
        discover_mcp_tools("http://mcp.test/mcp")
    assert isinstance(exc.value.__cause__, SSRFError)
    assert "non-public" in exc.value.__cause__.reason
    assert REFUSED_URL_MESSAGE in str(exc.value)
    assert REFUSED_URL_MESSAGE in call_mcp_tool("http://mcp.test/mcp", tool_name="echo")
    assert no_socket_connect == []


def test_mcp_client_redirect_to_private_is_blocked(dns, server, monkeypatch):
    monkeypatch.setenv(OUTBOUND_ALLOW_ENV, "start.test")
    dns.add("start.test", "127.0.0.1")
    target = _url(server, "127.0.0.1", "/mcp")
    url = _url(server, "start.test", f"/redirect/307?to={target}")
    with pytest.raises(McpError) as exc:
        discover_mcp_tools(url)
    assert isinstance(exc.value.__cause__, SSRFError)
    assert _paths(server) == ["/redirect/307"]


def test_api_call_block_refusal_is_the_guard(dns, no_socket_connect):
    dns.add("internal.test", "10.0.0.1")
    block = APICallBlock(config={"url": "http://internal.test/x", "method": "GET"})
    out = _run_async(block.execute(BlockInput()))
    assert out.status == "error"
    assert out.error == REFUSED_URL_MESSAGE
    assert no_socket_connect == []


def test_api_call_block_redirect_is_not_followed_to_private(dns, server, monkeypatch):
    monkeypatch.setenv(OUTBOUND_ALLOW_ENV, "start.test")
    dns.add("start.test", "127.0.0.1")
    target = _url(server, "127.0.0.1", "/secret")
    block = APICallBlock(
        config={"url": _url(server, "start.test", f"/redirect/307?to={target}")}
    )
    out = _run_async(block.execute(BlockInput()))
    assert out.data["status_code"] == 307
    assert _paths(server) == ["/redirect/307"]


def test_http_hook_refusal_is_the_guard(dns, no_socket_connect):
    dns.add("hook.test", "169.254.169.254")
    hooks = [
        HookConfig(
            event="OnRunStart",
            type="http",
            config={"url": "http://hook.test/h"},
            id="h1",
            position=0,
        )
    ]
    result = run_hooks("OnRunStart", "", {"message": "hi"}, None, hooks)
    assert result.executions[0].status == "failed"
    assert result.executions[0].message.startswith("Hook URL blocked")
    assert result.blocked is True
    assert no_socket_connect == []


# ---------------------------------------------------------------------------
# Address checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "answers",
    [("10.0.0.1", "8.8.8.8"), ("8.8.8.8", "10.0.0.1"), ("2606:4700::1", "::1")],
)
def test_any_private_answer_refuses_whatever_its_place(dns, answers):
    dns.add("mixed.test", *answers)
    with pytest.raises(SSRFError) as exc:
        check_url("http://mixed.test/")
    assert "non-public" in exc.value.reason


class GlibcLikeDNS(FakeDNS):
    """As FakeDNS, but numeric host forms that inet_aton accepts resolve, as
    the real resolver does without a network."""

    def __call__(self, host, port, family=0, type=0, proto=0, flags=0):
        name = host.decode() if isinstance(host, bytes) else host
        try:
            packed = socket.inet_aton(name)
        except OSError:
            return super().__call__(host, port, family, type, proto, flags)
        self.lookups.append(name)
        return [
            (
                socket.AF_INET,
                socket.SOCK_STREAM,
                6,
                "",
                (socket.inet_ntoa(packed), port),
            )
        ]


@pytest.mark.parametrize(
    "host",
    ["2130706433", "0x7f000001", "0x7f.0.0.1", "0177.0.0.1", "127.1", "0"],
)
def test_numeric_host_forms_are_refused_by_the_address_rule(monkeypatch, host):
    monkeypatch.setattr(socket, "getaddrinfo", GlibcLikeDNS())
    with pytest.raises(SSRFError) as exc:
        check_url(f"http://{host}/")
    assert not isinstance(exc.value, outbound.UnresolvableHostError)
    assert "non-public" in exc.value.reason


def test_confusable_fragment_connects_to_the_host_that_was_checked(
    dns, server, monkeypatch
):
    seen = []

    def record(conn, family, sockaddr):
        seen.append(sockaddr[0])
        raise OSError("offline test")

    monkeypatch.setattr(outbound, "_open_socket", record)
    url = f"http://8.8.8.8#@127.0.0.1:{server.server_address[1]}/echo"
    with pytest.raises(requests.ConnectionError):
        safe_request("GET", url, timeout=1)
    assert seen == ["8.8.8.8"]
    assert server.hits == []


@pytest.mark.parametrize(
    "url_tail",
    [
        "8.8.8.8\\@127.0.0.1:{port}/echo",
        "127.0.0.1:{port}\\@8.8.8.8/echo",
        "user:pw@127.0.0.1:{port}/echo",
        "8.8.8.8@127.0.0.1:{port}/echo",
    ],
)
def test_confusable_authority_is_refused(dns, server, url_tail):
    url = "http://" + url_tail.format(port=server.server_address[1])
    with pytest.raises(SSRFError):
        safe_request("GET", url, timeout=1)
    assert server.hits == []


def test_unparsable_resolver_answer_is_refused(monkeypatch):
    def weird(host, port, *a, **k):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("not-an-address", port))]

    monkeypatch.setattr(socket, "getaddrinfo", weird)
    with pytest.raises(SSRFError):
        check_url("http://weird.test/")


def test_scoped_link_local_answer_is_refused(monkeypatch):
    def scoped(host, port, *a, **k):
        return [
            (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("fe80::1%eth0", port, 0, 2))
        ]

    monkeypatch.setattr(socket, "getaddrinfo", scoped)
    with pytest.raises(SSRFError) as exc:
        check_url("http://scoped.test/")
    assert "non-public" in exc.value.reason


@pytest.mark.parametrize("address", ["2002:808:808::1", "2001:0:808:808::1"])
def test_six_to_four_and_teredo_with_public_ipv4_are_refused(address):
    assert outbound.is_public_address(ipaddress.ip_address(address)) is False


@pytest.mark.parametrize("address", ["168.63.129.16", "::ffff:168.63.129.16"])
def test_azure_platform_address_is_refused(address):
    assert outbound.is_public_address(ipaddress.ip_address(address)) is False


# ---------------------------------------------------------------------------
# Redirect rules
# ---------------------------------------------------------------------------


class TestRedirectHeaders:
    @pytest.fixture(autouse=True)
    def _allow(self, dns, monkeypatch):
        monkeypatch.setenv(OUTBOUND_ALLOW_ENV, "start.test,other.test")
        dns.add("start.test", "127.0.0.1")
        dns.add("other.test", "127.0.0.1")

    @pytest.mark.parametrize("same_origin", [True, False])
    def test_cookie_and_proxy_authorization_headers_are_dropped(
        self, server, same_origin
    ):
        target = "/echo" if same_origin else _url(server, "other.test", "/echo")
        safe_request(
            "GET",
            _url(server, "start.test", f"/redirect/307?to={target}"),
            headers={"Cookie": "session=abc", "Proxy-Authorization": "Basic x"},
            timeout=5,
        )
        first, second = server.hits
        assert first["headers"].get("Cookie") == "session=abc"
        assert first["headers"].get("Proxy-Authorization") == "Basic x"
        assert "Cookie" not in second["headers"]
        assert "Proxy-Authorization" not in second["headers"]

    def test_auth_kwarg_is_dropped_when_the_host_changes(self, server):
        target = _url(server, "other.test", "/echo")
        safe_request(
            "GET",
            _url(server, "start.test", f"/redirect/302?to={target}"),
            auth=("user", "pw"),
            timeout=5,
        )
        assert "Authorization" in server.hits[0]["headers"]
        assert "Authorization" not in server.hits[1]["headers"]

    def test_authorization_is_kept_on_a_same_origin_redirect(self, server):
        safe_request(
            "GET",
            _url(server, "start.test", "/redirect/302?to=/echo"),
            headers={"Authorization": "Bearer secret"},
            timeout=5,
        )
        assert server.hits[1]["headers"].get("Authorization") == "Bearer secret"

    def test_custom_headers_and_dict_cookies_do_follow_a_cross_origin_redirect(
        self, server
    ):
        # As with requests (documented in safe_request): only Authorization,
        # Cookie and Proxy-Authorization headers are dropped.
        target = _url(server, "other.test", "/echo")
        safe_request(
            "GET",
            _url(server, "start.test", f"/redirect/302?to={target}"),
            headers={"X-API-Key": "k"},
            cookies={"c": "1"},
            timeout=5,
        )
        assert server.hits[1]["headers"].get("X-API-Key") == "k"
        assert server.hits[1]["headers"].get("Cookie") == "c=1"

    def test_params_are_not_repeated_on_the_redirected_request(self, server):
        resp = safe_request(
            "GET",
            _url(server, "start.test", "/redirect/302"),
            params={"to": "/echo"},
            timeout=5,
        )
        assert resp.url == _url(server, "start.test", "/echo")

    def test_explicit_content_type_is_dropped_with_the_body(self, server):
        safe_request(
            "POST",
            _url(server, "start.test", "/redirect/302?to=/echo"),
            data=b"x=1",
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=5,
        )
        assert "Content-Type" not in server.hits[1]["headers"]

    def test_scheme_relative_location_is_checked(self, server, dns):
        dns.add("internal.test", "10.0.0.1")
        with pytest.raises(SSRFError):
            safe_request(
                "GET",
                _url(server, "start.test", "/redirect/302?to=//internal.test/secret"),
                timeout=5,
            )

    def test_max_redirects_zero_refuses_the_first_redirect(self, server):
        with pytest.raises(requests.TooManyRedirects):
            safe_request(
                "GET",
                _url(server, "start.test", "/redirect/302?to=/echo"),
                max_redirects=0,
                timeout=5,
            )
        assert _paths(server) == ["/redirect/302"]


class _RawRedirect:
    """A one-shot server that answers every request with a 302 and the given
    raw Location header bytes."""

    def __init__(self, location: bytes) -> None:
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(8)
        self.port = self.sock.getsockname()[1]
        self.requests = 0
        self.location = location
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            self.requests += 1
            conn.recv(65536)
            conn.sendall(
                b"HTTP/1.1 302 Found\r\nLocation: "
                + self.location
                + b"\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            )
            conn.close()

    def close(self):
        self.sock.close()


@pytest.mark.parametrize(
    "location", [b"http://[::1", b"http://x.test:99999/", b"http://\xff\xfe/"]
)
def test_malformed_location_is_an_ssrf_error(dns, monkeypatch, location):
    monkeypatch.setenv(OUTBOUND_ALLOW_ENV, "127.0.0.1/32")
    dns.add("x.test", "8.8.8.8")
    srv = _RawRedirect(location)
    try:
        with pytest.raises(SSRFError):
            safe_request("GET", f"http://127.0.0.1:{srv.port}/", timeout=5)
        assert srv.requests == 1
    finally:
        srv.close()


@pytest.mark.parametrize("location", [b"", b"   "])
def test_empty_location_returns_the_redirect(monkeypatch, location):
    monkeypatch.setenv(OUTBOUND_ALLOW_ENV, "127.0.0.1/32")
    srv = _RawRedirect(location)
    try:
        resp = safe_request("GET", f"http://127.0.0.1:{srv.port}/", timeout=5)
        assert resp.status_code == 302
        assert srv.requests == 1
    finally:
        srv.close()


# ---------------------------------------------------------------------------
# One message, the reason in the log
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "http://internal.test/a?secret=1",  # non-public
        "http://nowhere.test/a?secret=1",  # unresolvable
        "ftp://public.test/a",  # scheme
        "http://public.test\\@x/a",  # malformed
    ],
)
def test_every_refusal_has_one_message_and_one_log_line(dns, caplog, url):
    dns.add("internal.test", "10.0.0.1")
    dns.add("public.test", "8.8.8.8")
    with caplog.at_level(logging.WARNING, logger="agentic.outbound"):
        with pytest.raises(SSRFError) as exc:
            safe_request("GET", url, log_label="test caller")
    assert str(exc.value) == REFUSED_URL_MESSAGE
    lines = _refusals(caplog)
    assert len(lines) == 1
    assert "test caller" in lines[0] and "original URL" in lines[0]
    assert exc.value.reason in lines[0]
    assert "secret" not in lines[0] and "/a" not in lines[0]


def test_redirect_refusal_logs_the_hop(dns, server, monkeypatch, caplog):
    monkeypatch.setenv(OUTBOUND_ALLOW_ENV, "start.test")
    dns.add("start.test", "127.0.0.1")
    dns.add("internal.test", "10.0.0.1")
    url = _url(server, "start.test", "/redirect/302?to=http://internal.test/x")
    with caplog.at_level(logging.WARNING, logger="agentic.outbound"):
        with pytest.raises(SSRFError):
            safe_request("GET", url, timeout=5)
    lines = _refusals(caplog)
    assert len(lines) == 1
    assert "redirect 1" in lines[0] and "'internal.test'" in lines[0]
    assert "10.0.0.1" in lines[0]


def test_check_url_logs_once(dns, caplog):
    with caplog.at_level(logging.WARNING, logger="agentic.outbound"):
        with pytest.raises(outbound.UnresolvableHostError):
            check_url("http://nowhere.test/")
    assert len(_refusals(caplog)) == 1


def test_custom_tool_logs_its_name(dns, caplog):
    from agentic.agent.tools import CustomTool

    dns.add("internal.test", "10.0.0.1")
    tool = CustomTool(
        name="lookup",
        description="",
        input_schema={"type": "object"},
        endpoint="http://internal.test/api",
    )
    with caplog.at_level(logging.WARNING, logger="agentic.outbound"):
        assert tool.execute({}, None) == f"Error: {REFUSED_URL_MESSAGE}"
    lines = _refusals(caplog)
    assert len(lines) == 1 and "custom tool 'lookup'" in lines[0]


def test_unresolvable_and_internal_look_the_same_to_a_caller(dns):
    dns.add("internal.test", "10.0.0.1")
    errors = []
    for host in ("internal.test", "nowhere.test"):
        with pytest.raises(SSRFError) as exc:
            check_url(f"http://{host}/")
        errors.append(str(exc.value))
    assert errors[0] == errors[1] == REFUSED_URL_MESSAGE


# ---------------------------------------------------------------------------
# Allowlist parsing
# ---------------------------------------------------------------------------


@pytest.fixture
def fresh_allowlist():
    outbound._parse_allowlist.cache_clear()
    yield
    outbound._parse_allowlist.cache_clear()


def test_network_with_host_bits_is_ignored_not_widened(
    dns, monkeypatch, caplog, fresh_allowlist
):
    monkeypatch.setenv(OUTBOUND_ALLOW_ENV, "10.0.0.5/24")
    dns.add("neighbour.test", "10.0.0.9")
    with caplog.at_level(logging.WARNING, logger="agentic.outbound"):
        with pytest.raises(SSRFError):
            check_url("http://neighbour.test/")
    assert any("ignoring '10.0.0.5/24'" in r.getMessage() for r in caplog.records)


def test_admit_everything_warns(dns, monkeypatch, caplog, fresh_allowlist):
    monkeypatch.setenv(OUTBOUND_ALLOW_ENV, "0.0.0.0/0,::/0")
    dns.add("internal.test", "10.0.0.1")
    with caplog.at_level(logging.WARNING, logger="agentic.outbound"):
        check_url("http://internal.test/")
    assert sum("admits every address" in r.getMessage() for r in caplog.records) == 2


@pytest.mark.parametrize(
    "entry", ["10.0.0.5;10.0.0.6", "true", "on", "1", "http://svc", "svc:8080", "*.x"]
)
def test_garbage_entries_are_ignored_with_a_warning(
    dns, monkeypatch, caplog, fresh_allowlist, entry
):
    monkeypatch.setenv(OUTBOUND_ALLOW_ENV, entry)
    with caplog.at_level(logging.WARNING, logger="agentic.outbound"):
        assert outbound._load_allowlist() == outbound._Allowlist()
    assert any("ignoring" in r.getMessage() for r in caplog.records)


def test_allowlist_warning_is_logged_once_per_value(
    dns, monkeypatch, caplog, fresh_allowlist
):
    monkeypatch.setenv(OUTBOUND_ALLOW_ENV, "bad;entry")
    dns.add("public.test", "8.8.8.8")
    with caplog.at_level(logging.WARNING, logger="agentic.outbound"):
        for _ in range(3):
            check_url("http://public.test/")
    assert sum("ignoring" in r.getMessage() for r in caplog.records) == 1


def test_single_label_host_entry_is_kept(dns, monkeypatch, fresh_allowlist):
    monkeypatch.setenv(OUTBOUND_ALLOW_ENV, "redis, svc-1.internal")
    assert outbound._load_allowlist().hosts == {"redis", "svc-1.internal"}


# ---------------------------------------------------------------------------
# TLS settings
# ---------------------------------------------------------------------------


def test_verify_none_still_honours_the_ca_bundle_variable(dns, tls_server, monkeypatch):
    monkeypatch.setenv(OUTBOUND_ALLOW_ENV, "127.0.0.1/32")
    srv, cert = tls_server("secure.test")
    dns.add("secure.test", "127.0.0.1")
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", cert)
    url = f"https://secure.test:{srv.server_address[1]}/echo"
    assert safe_request("GET", url, verify=None, timeout=5).status_code == 200


def test_env_proxy_is_not_used_even_with_no_proxy_unset(dns, server, monkeypatch):
    monkeypatch.setenv(OUTBOUND_ALLOW_ENV, "127.0.0.1/32")
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(name, "http://10.255.255.1:3128")
    dns.add("svc.test", "127.0.0.1")
    resp = safe_request("GET", _url(server, "svc.test", "/echo"), timeout=5)
    assert resp.status_code == 200


# ---------------------------------------------------------------------------
# Total timeout and body cap
# ---------------------------------------------------------------------------


class _Drip:
    """Sends a chunked body one byte every 0.2 s for ``seconds``."""

    def __init__(self, seconds: float = 10.0, body: bytes | None = None) -> None:
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(8)
        self.port = self.sock.getsockname()[1]
        self.seconds = seconds
        self.body = body
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn):
        try:
            conn.recv(65536)
            if self.body is not None:
                conn.sendall(
                    b"HTTP/1.1 200 OK\r\nContent-Length: "
                    + str(len(self.body)).encode()
                    + b"\r\n\r\n"
                    + self.body
                )
                return
            conn.sendall(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n")
            end = time.monotonic() + self.seconds
            while time.monotonic() < end:
                conn.sendall(b"1\r\nx\r\n")
                time.sleep(0.2)
            conn.sendall(b"0\r\n\r\n")
        except OSError:
            pass
        finally:
            conn.close()

    def close(self):
        self.sock.close()


def test_total_timeout_bounds_a_dripping_body(monkeypatch):
    monkeypatch.setenv(OUTBOUND_ALLOW_ENV, "127.0.0.1/32")
    srv = _Drip(seconds=10)
    try:
        start = time.monotonic()
        with pytest.raises(requests.Timeout):
            safe_request(
                "GET", f"http://127.0.0.1:{srv.port}/", timeout=2, total_timeout=1
            )
        assert time.monotonic() - start < 3
    finally:
        srv.close()


def test_body_cap(monkeypatch):
    monkeypatch.setenv(OUTBOUND_ALLOW_ENV, "127.0.0.1/32")
    srv = _Drip(body=b"x" * 5000)
    try:
        url = f"http://127.0.0.1:{srv.port}/"
        assert safe_request("GET", url, timeout=5, max_body_bytes=5000).content == (
            b"x" * 5000
        )
        with pytest.raises(outbound.ResponseTooLargeError):
            safe_request("GET", url, timeout=5, max_body_bytes=4999)
    finally:
        srv.close()
