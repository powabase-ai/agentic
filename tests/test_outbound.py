"""Outbound URL safety (agentic.outbound): every user-configured outbound call
must reach public addresses only, pinned to the address that was checked.

All offline: `socket.getaddrinfo` is replaced by a fake resolver, and tests that
need a real socket talk to a server on 127.0.0.1, admitted through the
AGENTIC_OUTBOUND_ALLOW allowlist.
"""

from __future__ import annotations

import asyncio
import datetime
import ipaddress
import json
import socket
import ssl
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import pytest
import requests

from agentic import outbound
from agentic.agent.hooks import HookConfig, run_hooks
from agentic.agent.tools import CustomTool
from agentic.agent.url_validation import SSRFError as LegacySSRFError
from agentic.agent.url_validation import validate_url
from agentic.mcp.client import McpError, call_mcp_tool, discover_mcp_tools
from agentic.outbound import (
    OUTBOUND_ALLOW_ENV,
    SSRFError,
    UnresolvableHostError,
    check_url,
    is_public_address,
    safe_request,
)
from agentic.workflow.block import BlockInput
from agentic.workflow.blocks.api_call import APICallBlock

_real_getaddrinfo = socket.getaddrinfo


class FakeDNS:
    """Replaces socket.getaddrinfo. Host names map to a list of addresses, or
    to a list of such lists answered in turn (for rebinding). Standard IP
    literals are answered as the real resolver would; every other name that
    was not added, including numeric forms such as ``2130706433`` or
    ``127.1`` that the real resolver reads as an address, does not resolve
    (see ``GlibcLikeDNS`` in test_outbound_hardening.py for those)."""

    def __init__(self) -> None:
        self.records: dict[str, list] = {}
        self.lookups: list[str] = []

    def add(self, host: str, *addresses: str) -> None:
        self.records[host] = [list(addresses)]

    def add_sequence(self, host: str, *answers: list[str]) -> None:
        self.records[host] = [list(a) for a in answers]

    def count(self, host: str) -> int:
        return sum(1 for h in self.lookups if h == host)

    def __call__(self, host, port, family=0, type=0, proto=0, flags=0):
        name = host.decode() if isinstance(host, bytes) else host
        self.lookups.append(name)
        try:
            ipaddress.ip_address(name.split("%")[0])
        except ValueError:
            pass
        else:
            return _real_getaddrinfo(
                name, port, family, type, proto, flags | socket.AI_NUMERICHOST
            )
        answers = self.records.get(name.rstrip(".").lower())  # as DNS would
        if answers is None:
            raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")
        current = answers[0] if len(answers) == 1 else answers.pop(0)
        out = []
        for address in current:
            ip = ipaddress.ip_address(address)
            if ip.version == 4:
                out.append((socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port)))
            else:
                out.append(
                    (socket.AF_INET6, socket.SOCK_STREAM, 6, "", (address, port, 0, 0))
                )
        return out


@pytest.fixture
def dns(monkeypatch):
    fake = FakeDNS()
    monkeypatch.setattr(socket, "getaddrinfo", fake)
    monkeypatch.delenv(OUTBOUND_ALLOW_ENV, raising=False)
    return fake


@pytest.fixture
def no_connect(monkeypatch):
    """Fail the test if anything opens a pinned connection."""
    attempts: list = []

    def refuse(conn, family, sockaddr):
        attempts.append(sockaddr)
        raise AssertionError(f"unexpected connection to {sockaddr}")

    monkeypatch.setattr(outbound, "_open_socket", refuse)
    return attempts


# ---------------------------------------------------------------------------
# Local test server
# ---------------------------------------------------------------------------


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # keep test output quiet
        pass

    def _body(self) -> bytes:
        length = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(length) if length else b""

    def _respond(self, status, body=b"", headers=None):
        self.send_response(status)
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _handle(self):
        body = self._body()
        parts = urlsplit(self.path)
        query = parse_qs(parts.query)
        self.server.hits.append(
            {
                "method": self.command,
                "path": parts.path,
                "body": body,
                "headers": dict(self.headers),
            }
        )
        if parts.path.startswith("/redirect/"):
            status = int(parts.path.rsplit("/", 1)[1])
            self._respond(status, headers={"Location": query["to"][0]})
        elif parts.path.startswith("/chain/"):
            n = int(parts.path.rsplit("/", 1)[1])
            target = f"/chain/{n - 1}" if n > 0 else "/echo"
            self._respond(302, headers={"Location": target})
        elif parts.path == "/slow":
            time.sleep(1.0)
            self._respond(200, b"late")
        elif parts.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            for i in range(3):
                self.wfile.write(f"chunk{i}\n".encode())
                self.wfile.flush()
            self.close_connection = True
        elif parts.path == "/mcp":
            request = json.loads(body)
            if request["method"] == "tools/list":
                result = {
                    "tools": [{"name": "echo", "inputSchema": {"type": "object"}}]
                }
            else:
                result = {"content": [{"type": "text", "text": "pong"}]}
            payload = json.dumps(
                {"jsonrpc": "2.0", "id": request["id"], "result": result}
            )
            self._respond(
                200,
                f"event: message\ndata: {payload}\n\n".encode(),
                {"Content-Type": "text/event-stream"},
            )
        else:
            echo = json.dumps(
                {"method": self.command, "path": parts.path, "body": body.decode()}
            ).encode()
            self._respond(200, echo, {"Content-Type": "application/json"})

    do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = do_HEAD = _handle


class _QuietServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        # A client that timed out on /slow leaves a broken pipe behind.
        pass


def _start(server):
    server.hits = []
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
    )
    thread.start()
    return server


@pytest.fixture
def server():
    srv = _start(_QuietServer(("127.0.0.1", 0), _Handler))
    yield srv
    srv.shutdown()
    srv.server_close()


def _paths(srv) -> list[str]:
    return [h["path"] for h in srv.hits]


# ---------------------------------------------------------------------------
# is_public_address / check_url
# ---------------------------------------------------------------------------


class TestIsPublicAddress:
    @pytest.mark.parametrize(
        "address",
        [
            "10.0.0.5",
            "172.16.3.4",
            "192.168.1.1",
            "127.0.0.1",
            "169.254.169.254",
            "100.64.0.1",
            "100.127.255.254",
            "0.0.0.0",
            "224.0.0.1",
            "240.0.0.1",
            "255.255.255.255",
            "203.0.113.7",
            "::1",
            "::",
            "fe80::1",
            "fd00::1",
            "fec0::1",
            "ff02::1",
            "::ffff:127.0.0.1",
            "::ffff:10.0.0.1",
            "::ffff:100.64.0.1",
            "64:ff9b::a00:1",
            "64:ff9b::7f00:1",
            "2002:7f00:1::1",
            "2002:a00:1::1",
            "::7f00:1",
            "2001::1",
        ],
    )
    def test_refuses(self, address):
        assert is_public_address(ipaddress.ip_address(address)) is False

    @pytest.mark.parametrize(
        "address",
        [
            "8.8.8.8",
            "93.184.215.14",
            "2606:4700::1111",
            "::ffff:8.8.8.8",
            "64:ff9b::808:808",
        ],
    )
    def test_admits(self, address):
        assert is_public_address(ipaddress.ip_address(address)) is True


class TestCheckUrl:
    @pytest.mark.parametrize(
        "address",
        [
            "10.1.2.3",
            "127.0.0.1",
            "169.254.169.254",
            "100.64.0.9",
            "::ffff:127.0.0.1",
            "::1",
            "fd12::1",
        ],
    )
    def test_host_resolving_to_non_public_address_is_refused(self, dns, address):
        dns.add("evil.test", address)
        with pytest.raises(SSRFError) as exc:
            check_url("https://evil.test/x")
        assert "non-public" in exc.value.reason
        # The message a model may see is always the same one.
        assert str(exc.value) == outbound.REFUSED_URL_MESSAGE

    def test_host_with_one_public_and_one_private_address_is_refused(self, dns):
        dns.add("mixed.test", "8.8.8.8", "10.0.0.1")
        with pytest.raises(SSRFError):
            check_url("http://mixed.test/")
        dns.add("mixed6.test", "2606:4700::1111", "fe80::1")
        with pytest.raises(SSRFError):
            check_url("http://mixed6.test/")

    def test_public_host_passes(self, dns):
        dns.add("public.test", "8.8.8.8", "2606:4700::1111")
        check_url("https://public.test/api?q=1")

    @pytest.mark.parametrize(
        "url",
        [
            "http://127.0.0.1/",
            "http://[::1]/",
            "http://[::ffff:169.254.169.254]/",
            "http://100.64.0.1/",
            "http://[64:ff9b::7f00:1]/",  # NAT64 of 127.0.0.1
        ],
    )
    def test_literal_internal_addresses_are_refused(self, dns, url):
        with pytest.raises(SSRFError):
            check_url(url)

    @pytest.mark.parametrize(
        "url",
        [
            "",
            "file:///etc/passwd",
            "gopher://x.test/",
            "ftp://x.test/",
            "example.com/api",
            "http:///nohost",
        ],
    )
    def test_malformed_or_non_http_urls_are_refused(self, dns, url):
        with pytest.raises(SSRFError):
            check_url(url)

    def test_unresolvable_host_raises_its_own_ssrf_error(self, dns):
        with pytest.raises(UnresolvableHostError):
            check_url("http://nowhere.test/")
        assert issubclass(UnresolvableHostError, SSRFError)

    def test_legacy_import_path_is_the_same_class(self):
        assert LegacySSRFError is SSRFError
        assert issubclass(SSRFError, ValueError)

    @pytest.mark.parametrize(
        "url",
        [
            "http://public.test\\@127.0.0.1:8000/",  # httpx reads 127.0.0.1
            "http://public.test\\x",
            "http://public.test/a\\b",
            "http://public.test/\tx",
            "http://public.test/\nx",
            "http://public.test/\x00",
            "http://public.test/\x7f",
            "http://public.test/a b",
            " http://public.test/",
            "http://public.test/\u00a0",
        ],
    )
    def test_backslash_control_and_whitespace_are_refused(self, dns, url):
        dns.add("public.test", "8.8.8.8")
        with pytest.raises(SSRFError):
            check_url(url)

    def test_host_read_differently_by_urlsplit_is_refused(self, dns):
        # requests decodes the percent-encoded host to 127.0.0.1; urlsplit
        # (and so a client built on it) keeps it as written.
        with pytest.raises(SSRFError):
            check_url("http://%31%32%37.0.0.1/")

    def test_a_canonical_host_other_than_the_one_urlsplit_reads_is_refused(
        self, dns, monkeypatch
    ):
        # The second layer of _strict_canonical_url: no known URL gets past
        # the character check and still reads two ways, so make the
        # canonical form disagree with urlsplit directly. Both hosts are
        # public, so only that comparison can refuse it.
        import agentic.outbound as outbound

        dns.add("public.test", "8.8.8.8")
        dns.add("other.test", "8.8.4.4")
        real = outbound._canonical_url
        monkeypatch.setattr(
            outbound,
            "_canonical_url",
            lambda url: real(url).replace("public.test", "other.test"),
        )
        with pytest.raises(SSRFError) as excinfo:
            check_url("http://public.test/x")
        assert "another host" in excinfo.value.reason

    def test_idn_host_passes(self, dns):
        dns.add("xn--bcher-kva.test", "8.8.8.8")
        check_url("https://bücher.test/x")
        check_url("https://BÜCHER.test./x")


class TestCheckModelIdentifier:
    @pytest.mark.parametrize(
        "model",
        [
            "huggingface/http://10.0.0.1/embed",
            "oobabooga/https://internal.svc/x",
            "HTTP://x",
            "a://b",
        ],
    )
    def test_url_shaped_model_is_refused(self, model):
        with pytest.raises(outbound.UnsafeModelIdentifierError):
            outbound.check_model_identifier(model)
        assert issubclass(outbound.UnsafeModelIdentifierError, ValueError)

    @pytest.mark.parametrize(
        "model",
        ["text-embedding-3-small", "openai/gpt-5.4", "cohere/rerank-v3.5", "a:b", ""],
    )
    def test_model_name_passes(self, model):
        outbound.check_model_identifier(model)


def test_refused_url_message_text():
    assert outbound.REFUSED_URL_MESSAGE == (
        "This URL can't be reached: its host does not resolve to a public address."
    )


class TestAllowlist:
    def test_off_by_default(self, dns):
        dns.add("svc.internal", "10.1.2.3")
        with pytest.raises(SSRFError):
            check_url("http://svc.internal/")

    def test_cidr_admits_exactly_its_range(self, dns, monkeypatch):
        monkeypatch.setenv(OUTBOUND_ALLOW_ENV, "10.1.0.0/16, 192.168.5.5")
        dns.add("in.test", "10.1.2.3")
        dns.add("out.test", "10.2.0.1")
        dns.add("single.test", "192.168.5.5")
        dns.add("neighbour.test", "192.168.5.6")
        check_url("http://in.test/")
        check_url("http://single.test/")
        check_url("http://10.1.9.9:8080/")
        with pytest.raises(SSRFError):
            check_url("http://out.test/")
        with pytest.raises(SSRFError):
            check_url("http://neighbour.test/")
        with pytest.raises(SSRFError):
            check_url("http://127.0.0.1/")

    def test_host_name_admits_only_that_host(self, dns, monkeypatch):
        monkeypatch.setenv(OUTBOUND_ALLOW_ENV, "svc.internal")
        dns.add("svc.internal", "10.9.9.9")
        dns.add("other.internal", "10.9.9.9")
        dns.add("sub.svc.internal", "10.9.9.9")
        check_url("http://svc.internal/")
        check_url("http://SVC.internal./")
        with pytest.raises(SSRFError):
            check_url("http://other.internal/")
        with pytest.raises(SSRFError):
            check_url("http://sub.svc.internal/")
        # The host name does not admit its address under another name.
        with pytest.raises(SSRFError):
            check_url("http://10.9.9.9/")

    def test_read_at_call_time(self, dns, monkeypatch):
        dns.add("svc.internal", "10.9.9.9")
        with pytest.raises(SSRFError):
            check_url("http://svc.internal/")
        monkeypatch.setenv(OUTBOUND_ALLOW_ENV, "svc.internal")
        check_url("http://svc.internal/")
        monkeypatch.delenv(OUTBOUND_ALLOW_ENV)
        with pytest.raises(SSRFError):
            check_url("http://svc.internal/")

    def test_invalid_entries_admit_nothing(self, dns, monkeypatch):
        monkeypatch.setenv(OUTBOUND_ALLOW_ENV, "10.0.0.0/33, *.internal, ,not a host")
        dns.add("svc.internal", "10.0.0.1")
        with pytest.raises(SSRFError):
            check_url("http://svc.internal/")
        with pytest.raises(SSRFError):
            check_url("http://10.0.0.1/")

    def test_schemes_stay_refused(self, dns, monkeypatch):
        monkeypatch.setenv(OUTBOUND_ALLOW_ENV, "0.0.0.0/0")
        with pytest.raises(SSRFError):
            check_url("file:///etc/passwd")


class TestValidateUrlStatic:
    """validate_url stays the no-DNS check; it now shares the address rule."""

    def test_shared_address_space_is_refused(self):
        with pytest.raises(SSRFError, match="public address"):
            validate_url("http://100.64.0.1/")

    def test_nat64_embedded_private_is_refused(self):
        with pytest.raises(SSRFError, match="public address"):
            validate_url("http://[64:ff9b::a9fe:a9fe]/")

    def test_does_not_resolve(self, dns):
        validate_url("https://whatever.test/")
        assert dns.lookups == []

    def test_allowlist_applies(self, monkeypatch):
        monkeypatch.setenv(OUTBOUND_ALLOW_ENV, "10.0.0.0/8,localhost")
        validate_url("http://10.2.3.4/")
        validate_url("http://localhost:9000/")


# ---------------------------------------------------------------------------
# safe_request
# ---------------------------------------------------------------------------


def _url(srv, host: str, path: str) -> str:
    return f"http://{host}:{srv.server_address[1]}{path}"


class TestSafeRequestPinning:
    def test_dns_rebinding_cannot_reach_second_answer(self, dns, server, monkeypatch):
        # First answer is admitted (127.0.0.1 is allowlisted for the test
        # server); any later lookup would answer a private address. There is no
        # later lookup: the connection goes to the address that was checked.
        monkeypatch.setenv(OUTBOUND_ALLOW_ENV, "127.0.0.1/32")
        dns.add_sequence("rebind.test", ["127.0.0.1"], ["10.0.0.1"], ["10.0.0.1"])
        resp = safe_request("GET", _url(server, "rebind.test", "/echo"), timeout=5)
        assert resp.status_code == 200
        assert _paths(server) == ["/echo"]
        assert dns.count("rebind.test") == 1

    def test_connects_to_checked_public_address_only(self, dns, monkeypatch):
        dns.add_sequence("rebind.test", ["8.8.8.8"], ["127.0.0.1"])
        seen = []

        def record(conn, family, sockaddr):
            seen.append(sockaddr[0])
            raise OSError("offline test")

        monkeypatch.setattr(outbound, "_open_socket", record)
        with pytest.raises(requests.ConnectionError) as exc:
            safe_request("GET", "http://rebind.test/", timeout=1)
        assert seen == ["8.8.8.8"]
        assert dns.count("rebind.test") == 1
        assert "8.8.8.8" not in str(exc.value)

    def test_private_host_never_connects(self, dns, no_connect):
        dns.add("internal.test", "10.0.0.1")
        with pytest.raises(SSRFError):
            safe_request("GET", "http://internal.test/")
        assert no_connect == []

    def test_env_proxy_is_not_used(self, dns, server, monkeypatch):
        # A proxy would do its own DNS lookup and defeat the pin.
        monkeypatch.setenv(OUTBOUND_ALLOW_ENV, "127.0.0.1/32")
        monkeypatch.setenv("HTTP_PROXY", "http://10.255.255.1:3128")
        monkeypatch.setenv("http_proxy", "http://10.255.255.1:3128")
        dns.add("svc.test", "127.0.0.1")
        resp = safe_request("GET", _url(server, "svc.test", "/echo"), timeout=5)
        assert resp.status_code == 200

    @pytest.mark.parametrize("kwarg", ["allow_redirects", "proxies"])
    def test_refuses_kwargs_that_would_bypass_it(self, kwarg):
        with pytest.raises(TypeError):
            safe_request("GET", "http://x.test/", **{kwarg: False})


class TestSafeRequestRedirects:
    @pytest.fixture(autouse=True)
    def _allow_test_host(self, dns, monkeypatch):
        # The start host is admitted by name; 127.0.0.1 as such is not.
        monkeypatch.setenv(OUTBOUND_ALLOW_ENV, "start.test")
        dns.add("start.test", "127.0.0.1")
        dns.add("internal.test", "127.0.0.1")
        dns.add("metadata.test", "169.254.169.254")

    def test_redirect_to_private_literal_is_refused_at_the_hop(self, server):
        target = _url(server, "127.0.0.1", "/secret")
        with pytest.raises(SSRFError):
            safe_request(
                "GET",
                _url(server, "start.test", f"/redirect/302?to={target}"),
                timeout=5,
            )
        assert _paths(server) == ["/redirect/302"]

    def test_redirect_to_private_name_is_refused_at_the_hop(self, server):
        target = _url(server, "internal.test", "/secret")
        with pytest.raises(SSRFError):
            safe_request(
                "GET",
                _url(server, "start.test", f"/redirect/307?to={target}"),
                timeout=5,
            )
        assert _paths(server) == ["/redirect/307"]

    def test_redirect_to_metadata_is_refused(self, server):
        with pytest.raises(SSRFError):
            safe_request(
                "GET",
                _url(
                    server,
                    "start.test",
                    "/redirect/301?to=http://metadata.test/latest/",
                ),
                timeout=5,
            )

    def test_redirect_to_non_http_scheme_is_refused(self, server):
        with pytest.raises(SSRFError):
            safe_request(
                "GET",
                _url(server, "start.test", "/redirect/302?to=file:///etc/passwd"),
                timeout=5,
            )

    def test_chain_is_followed_up_to_the_limit(self, server):
        resp = safe_request("GET", _url(server, "start.test", "/chain/4"), timeout=5)
        assert resp.status_code == 200
        assert resp.json()["path"] == "/echo"
        assert len(resp.history) == 5
        assert resp.url == _url(server, "start.test", "/echo")

        resp = safe_request(
            "GET", _url(server, "start.test", "/chain/1"), timeout=5, max_redirects=2
        )
        assert resp.status_code == 200

    def test_chain_beyond_the_limit_raises(self, server):
        with pytest.raises(requests.TooManyRedirects):
            safe_request("GET", _url(server, "start.test", "/chain/5"), timeout=5)
        server.hits.clear()
        with pytest.raises(requests.TooManyRedirects):
            safe_request(
                "GET",
                _url(server, "start.test", "/chain/1"),
                timeout=5,
                max_redirects=1,
            )
        assert "/echo" not in _paths(server)

    def test_follow_redirects_false_returns_the_redirect(self, server):
        target = _url(server, "internal.test", "/secret")
        resp = safe_request(
            "GET",
            _url(server, "start.test", f"/redirect/302?to={target}"),
            timeout=5,
            follow_redirects=False,
        )
        assert resp.status_code == 302
        assert _paths(server) == ["/redirect/302"]

    @pytest.mark.parametrize("status", [307, 308])
    def test_307_and_308_keep_method_and_body(self, server, status):
        resp = safe_request(
            "POST",
            _url(server, "start.test", f"/redirect/{status}?to=/echo"),
            json={"a": 1},
            timeout=5,
        )
        assert resp.json() == {"method": "POST", "path": "/echo", "body": '{"a": 1}'}

    @pytest.mark.parametrize("status", [301, 302, 303])
    def test_301_302_303_turn_post_into_get_without_body(self, server, status):
        resp = safe_request(
            "POST",
            _url(server, "start.test", f"/redirect/{status}?to=/echo"),
            json={"a": 1},
            timeout=5,
        )
        assert resp.json() == {"method": "GET", "path": "/echo", "body": ""}
        assert "Content-Type" not in server.hits[-1]["headers"]

    def test_authorization_is_dropped_when_the_host_changes(
        self, server, dns, monkeypatch
    ):
        monkeypatch.setenv(OUTBOUND_ALLOW_ENV, "start.test,other.test")
        dns.add("other.test", "127.0.0.1")
        target = _url(server, "other.test", "/echo")
        safe_request(
            "GET",
            _url(server, "start.test", f"/redirect/302?to={target}"),
            headers={"Authorization": "Bearer secret"},
            timeout=5,
        )
        assert server.hits[0]["headers"].get("Authorization") == "Bearer secret"
        assert "Authorization" not in server.hits[1]["headers"]


class TestSafeRequestTransport:
    @pytest.fixture(autouse=True)
    def _allow(self, dns, monkeypatch):
        monkeypatch.setenv(OUTBOUND_ALLOW_ENV, "127.0.0.0/8")
        dns.add("svc.test", "127.0.0.1")

    def test_timeout_still_applies(self, server):
        with pytest.raises(requests.Timeout):
            safe_request("GET", _url(server, "svc.test", "/slow"), timeout=0.3)

    def test_streaming_still_works(self, server):
        resp = safe_request(
            "GET", _url(server, "svc.test", "/stream"), stream=True, timeout=5
        )
        lines = [line for line in resp.iter_lines() if line]
        assert lines == [b"chunk0", b"chunk1", b"chunk2"]
        resp.close()

    def test_params_and_headers_pass_through(self, server):
        resp = safe_request(
            "PUT",
            _url(server, "svc.test", "/echo"),
            params={"q": "1"},
            headers={"X-Test": "yes"},
            data=b"raw",
            timeout=5,
        )
        assert resp.json() == {"method": "PUT", "path": "/echo", "body": "raw"}
        assert server.hits[0]["headers"]["X-Test"] == "yes"
        assert resp.url.endswith("/echo?q=1")

    def test_next_checked_address_is_tried_when_one_refuses(self, dns, server):
        # Nothing listens on 127.0.0.2 (the server is bound to 127.0.0.1).
        dns.add("two.test", "127.0.0.2", "127.0.0.1")
        resp = safe_request("GET", _url(server, "two.test", "/echo"), timeout=5)
        assert resp.status_code == 200
        assert dns.count("two.test") == 1

    def test_internationalised_host_name(self, dns, server):
        dns.add("xn--bcher-kva.test", "127.0.0.1")
        resp = safe_request("GET", _url(server, "bücher.test", "/echo"), timeout=5)
        assert resp.status_code == 200
        assert server.hits[0]["headers"]["Host"].startswith("xn--bcher-kva.test")

    def test_connection_refused_is_a_requests_error(self, dns):
        # Find a closed port.
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        with pytest.raises(requests.ConnectionError):
            safe_request("GET", f"http://svc.test:{port}/", timeout=2)


# ---------------------------------------------------------------------------
# HTTPS: the certificate is verified against the URL's host name
# ---------------------------------------------------------------------------


def _self_signed(tmp_path, name: str):
    # cryptography is a dev dependency: a missing one fails here, not skips.
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    key = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)])
    now = datetime.datetime.now(datetime.UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(
            x509.SubjectAlternativeName([x509.DNSName(name)]), critical=False
        )
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )
    cert_path = tmp_path / f"{name}.pem"
    key_path = tmp_path / f"{name}.key"
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return str(cert_path), str(key_path)


@pytest.fixture
def tls_server(tmp_path):
    def start(cert_name: str):
        cert, key = _self_signed(tmp_path, cert_name)
        srv = _QuietServer(("127.0.0.1", 0), _Handler)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(cert, key)
        srv.sni = []
        ctx.sni_callback = lambda sock, name, c: srv.sni.append(name)
        srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
        started.append(_start(srv))
        return srv, cert

    started: list = []
    yield start
    for srv in started:
        srv.shutdown()
        srv.server_close()


class TestSafeRequestHttps:
    @pytest.fixture(autouse=True)
    def _allow(self, dns, monkeypatch):
        monkeypatch.setenv(OUTBOUND_ALLOW_ENV, "127.0.0.1/32")
        dns.add("secure.test", "127.0.0.1")

    def test_certificate_is_checked_against_the_host_name(self, tls_server):
        srv, cert = tls_server("secure.test")
        url = f"https://secure.test:{srv.server_address[1]}/echo"
        resp = safe_request("GET", url, verify=cert, timeout=5)
        assert resp.status_code == 200
        # SNI carried the host name, not the pinned address.
        assert srv.sni == ["secure.test"]

    def test_certificate_for_another_name_is_refused(self, tls_server):
        srv, cert = tls_server("other.test")
        url = f"https://secure.test:{srv.server_address[1]}/echo"
        with pytest.raises(requests.exceptions.SSLError):
            safe_request("GET", url, verify=cert, timeout=5)
        assert srv.hits == []


# ---------------------------------------------------------------------------
# Every user-configured caller goes through the check
# ---------------------------------------------------------------------------


class TestCallersGoThroughTheCheck:
    def test_custom_tool(self, dns, no_connect):
        dns.add("internal.test", "10.0.0.1")
        tool = CustomTool(
            name="t",
            description="",
            input_schema={"type": "object"},
            endpoint="http://internal.test/api",
        )
        result = tool.execute({}, None)
        assert result == f"Error: {outbound.REFUSED_URL_MESSAGE}"
        assert no_connect == []

    def test_custom_tool_redirect_to_private_is_blocked(self, dns, server, monkeypatch):
        monkeypatch.setenv(OUTBOUND_ALLOW_ENV, "start.test")
        dns.add("start.test", "127.0.0.1")
        target = _url(server, "127.0.0.1", "/secret")
        tool = CustomTool(
            name="t",
            description="",
            input_schema={"type": "object"},
            endpoint=_url(server, "start.test", f"/redirect/307?to={target}"),
        )
        assert tool.execute({}, None) == f"Error: {outbound.REFUSED_URL_MESSAGE}"
        assert "/secret" not in _paths(server)

    def test_custom_tool_reaches_allowed_endpoint(self, dns, server, monkeypatch):
        monkeypatch.setenv(OUTBOUND_ALLOW_ENV, "127.0.0.1/32")
        dns.add("svc.test", "127.0.0.1")
        tool = CustomTool(
            name="t",
            description="",
            input_schema={"type": "object"},
            endpoint=_url(server, "svc.test", "/echo"),
        )
        assert json.loads(tool.execute({"q": 1}, None))["body"] == '{"q": 1}'

    def test_http_hook(self, dns, no_connect):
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
        # OnRunStart can block, so a refused hook URL denies (fail closed).
        assert result.blocked is True
        assert result.executions[0].status == "failed"
        assert result.executions[0].message.startswith("Hook URL blocked")
        assert "169.254" not in (result.executions[0].message or "")
        assert no_connect == []

    def test_http_hook_redirect_to_private_is_blocked(self, dns, server, monkeypatch):
        monkeypatch.setenv(OUTBOUND_ALLOW_ENV, "start.test")
        dns.add("start.test", "127.0.0.1")
        target = _url(server, "127.0.0.1", "/secret")
        hooks = [
            HookConfig(
                event="OnRunStart",
                type="http",
                config={
                    "url": _url(server, "start.test", f"/redirect/307?to={target}")
                },
                id="h1",
                position=0,
            )
        ]
        result = run_hooks("OnRunStart", "", {"message": "hi"}, None, hooks)
        assert result.executions[0].status == "failed"
        assert result.blocked is True
        assert "/secret" not in _paths(server)

    def test_mcp_client(self, dns, no_connect):
        dns.add("mcp.test", "10.0.0.7")
        with pytest.raises(McpError) as exc:
            discover_mcp_tools("http://mcp.test/mcp")
        assert "10.0.0.7" not in str(exc.value)
        result = call_mcp_tool("http://mcp.test/mcp", tool_name="echo")
        assert result.startswith("Error calling MCP tool")
        assert "10.0.0.7" not in result
        assert no_connect == []

    def test_mcp_client_works_against_allowed_server(self, dns, server, monkeypatch):
        monkeypatch.setenv(OUTBOUND_ALLOW_ENV, "127.0.0.1/32")
        dns.add("mcp.test", "127.0.0.1")
        url = _url(server, "mcp.test", "/mcp")
        assert [t.name for t in discover_mcp_tools(url)] == ["echo"]
        assert call_mcp_tool(url, tool_name="echo") == "pong"

    def test_api_call_block(self, dns, no_connect):
        dns.add("internal.test", "10.0.0.1")
        block = APICallBlock(config={"url": "http://internal.test/x", "method": "GET"})
        out = asyncio.run(block.execute(BlockInput()))
        assert out.status == "error"
        assert "10.0.0.1" not in (out.error or "")
        assert no_connect == []

    def test_api_call_block_works_against_allowed_server(
        self, dns, server, monkeypatch
    ):
        monkeypatch.setenv(OUTBOUND_ALLOW_ENV, "127.0.0.1/32")
        dns.add("svc.test", "127.0.0.1")
        block = APICallBlock(
            config={
                "url": _url(server, "svc.test", "/echo"),
                "method": "POST",
                "body": "héllo",
                "params": {"a": "b"},
            }
        )
        out = asyncio.run(block.execute(BlockInput()))
        assert out.status == "success"
        assert out.data["status_code"] == 200
        assert out.data["output"]["body"] == "héllo"

    def test_api_call_block_does_not_follow_redirects(self, dns, server, monkeypatch):
        # A 3xx is returned to the workflow, not followed.
        monkeypatch.setenv(OUTBOUND_ALLOW_ENV, "127.0.0.1/32")
        dns.add("svc.test", "127.0.0.1")
        block = APICallBlock(
            config={"url": _url(server, "svc.test", "/redirect/302?to=/echo")}
        )
        out = asyncio.run(block.execute(BlockInput()))
        assert out.data["status_code"] == 302
        assert _paths(server) == ["/redirect/302"]
