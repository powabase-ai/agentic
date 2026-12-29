"""LiteLLMReranker with a custom api_base: litellm's request goes through a
client pinned to the checked address (no redirects, no proxy, one DNS
lookup), and a provider whose litellm path cannot take that client is refused
a custom api_base. End to end against a local server on 127.0.0.1 (admitted
through AGENTIC_OUTBOUND_ALLOW); the host name is answered by a fake resolver.
"""

from __future__ import annotations

import json
import socket
from http.server import BaseHTTPRequestHandler

import httpx
import pytest

from agentic import outbound
from agentic.knowledge.reranker.litellm import (
    PINNABLE_RERANK_PROVIDERS,
    LiteLLMReranker,
)
from agentic.outbound import OUTBOUND_ALLOW_ENV, SSRFError, pinned_httpx_client
from tests.test_outbound import _QuietServer, _self_signed, _start

_RERANK_ANSWER = json.dumps(
    {"id": "r", "results": [{"index": 0, "relevance_score": 0.9}], "meta": {}}
).encode()


class _RerankHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(length)
        self.server.hits.append(self.path)
        if self.server.redirect_to:
            self.send_response(307)
            self.send_header("Location", self.server.redirect_to)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(_RERANK_ANSWER)))
        self.end_headers()
        self.wfile.write(_RERANK_ANSWER)

    do_GET = do_POST


@pytest.fixture
def rerank_server(monkeypatch):
    monkeypatch.setenv(OUTBOUND_ALLOW_ENV, "127.0.0.1/32")
    srv = _start(_QuietServer(("127.0.0.1", 0), _RerankHandler))
    srv.redirect_to = None
    yield srv
    srv.shutdown()
    srv.server_close()


def _base(srv, host="rr.test") -> str:
    return f"http://{host}:{srv.server_address[1]}"


def test_custom_api_base_reaches_the_checked_address(dns, rerank_server):
    dns.add("rr.test", "127.0.0.1")
    reranker = LiteLLMReranker(
        model="cohere/rerank-v3.5", api_key="k", api_base=_base(rerank_server)
    )
    results = reranker.rerank("q", ["doc"])
    assert [r.index for r in results] == [0]
    assert rerank_server.hits == ["/v2/rerank"]


def test_redirect_from_the_api_base_is_not_followed(dns, rerank_server):
    # litellm's own client follows redirects; the pinned one must not.
    dns.add("rr.test", "127.0.0.1")
    rerank_server.redirect_to = "/elsewhere"
    reranker = LiteLLMReranker(
        model="cohere/rerank-v3.5", api_key="k", api_base=_base(rerank_server)
    )
    with pytest.raises(Exception):  # noqa: B017 - litellm wraps the 307
        reranker.rerank("q", ["doc"])
    assert rerank_server.hits == ["/v2/rerank"]


def test_dns_rebinding_cannot_move_the_request(dns, rerank_server):
    # First answer checked and used; a second lookup would get 10.0.0.1.
    dns.add_sequence("rr.test", ["127.0.0.1"], ["10.0.0.1"], ["10.0.0.1"])
    reranker = LiteLLMReranker(
        model="cohere/rerank-v3.5", api_key="k", api_base=_base(rerank_server)
    )
    assert reranker.rerank("q", ["doc"])
    assert dns.count("rr.test") == 1


def test_backslash_api_base_is_refused_before_any_request(dns, rerank_server):
    dns.add("rr.test", "8.8.8.8")
    api_base = f"http://rr.test\\@127.0.0.1:{rerank_server.server_address[1]}"
    reranker = LiteLLMReranker(
        model="cohere/rerank-v3.5", api_key="k", api_base=api_base
    )
    with pytest.raises(SSRFError):
        reranker.rerank("q", ["doc"])
    assert rerank_server.hits == []


def test_internal_api_base_is_refused(dns, monkeypatch):
    dns.add("internal.test", "10.0.0.1")
    connects = []
    monkeypatch.setattr(
        socket.socket, "connect", lambda self, addr: connects.append(addr)
    )
    reranker = LiteLLMReranker(
        model="cohere/rerank-v3.5", api_key="k", api_base="http://internal.test"
    )
    with pytest.raises(SSRFError):
        reranker.rerank("q", ["doc"])
    assert connects == []


def test_env_proxy_is_not_used(dns, rerank_server, monkeypatch):
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(name, "http://10.255.255.1:3128")
    dns.add("rr.test", "127.0.0.1")
    reranker = LiteLLMReranker(
        model="cohere/rerank-v3.5", api_key="k", api_base=_base(rerank_server)
    )
    assert reranker.rerank("q", ["doc"])
    assert rerank_server.hits == ["/v2/rerank"]


def test_api_base_in_provider_params_is_pinned_too(dns, rerank_server):
    dns.add_sequence("rr.test", ["127.0.0.1"], ["10.0.0.1"])
    reranker = LiteLLMReranker(model="cohere/rerank-v3.5", api_key="k")
    reranker.provider_params = {"api_base": _base(rerank_server)}
    assert reranker.rerank("q", ["doc"])
    assert dns.count("rr.test") == 1


@pytest.mark.parametrize(
    "model", ["together_ai/Salesforce/Llama-Rank-V1", "bedrock/amazon.rerank-v1:0"]
)
def test_provider_that_cannot_take_the_client_is_refused_an_api_base(
    dns, rerank_server, model
):
    dns.add("rr.test", "127.0.0.1")
    reranker = LiteLLMReranker(model=model, api_key="k", api_base=_base(rerank_server))
    with pytest.raises(ValueError, match="not supported for reranker provider"):
        reranker.rerank("q", ["doc"])
    assert rerank_server.hits == []


def test_no_api_base_leaves_litellm_its_own_client(monkeypatch):
    seen = {}

    def fake_rerank(**kwargs):
        seen.update(kwargs)

        class R:
            results = [{"index": 0, "relevance_score": 1.0}]

        return R()

    monkeypatch.setattr("litellm.rerank", fake_rerank)
    LiteLLMReranker(model="cohere/rerank-v3.5", api_key="k").rerank("q", ["doc"])
    assert "client" not in seen


def test_pinnable_providers_match_litellm_rerank_paths():
    """Every pinnable provider's branch in litellm's rerank passes `client`.
    A litellm upgrade that drops it for one fails here."""
    import inspect

    import litellm
    from litellm.rerank_api import main

    source = inspect.getsource(main.rerank)
    branches = source.split("elif _custom_llm_provider == ")
    for provider in PINNABLE_RERANK_PROVIDERS:
        enum_name = litellm.LlmProviders(provider).name
        branch = next(
            (b for b in branches if b.startswith(f"litellm.LlmProviders.{enum_name}")),
            None,
        )
        if branch is None:
            # Cohere/litellm_proxy share the first branch; the rest use the
            # generic else branch at the end.
            branch = (
                branches[0]
                if enum_name in ("COHERE", "LITELLM_PROXY")
                else branches[-1].split("else:", 1)[1]
            )
        body = branch.split("elif ", 1)[0]
        assert "client=client" in body, provider


class TestPinnedHttpxClient:
    def test_one_lookup_for_every_request(self, dns, rerank_server):
        dns.add_sequence("rr.test", ["127.0.0.1"], ["10.0.0.1"], ["10.0.0.1"])
        with pinned_httpx_client(_base(rerank_server)) as client:
            for _ in range(3):
                assert client.post(_base(rerank_server) + "/x").status_code == 200
        assert dns.count("rr.test") == 1
        assert rerank_server.hits == ["/x", "/x", "/x"]

    def test_other_endpoint_is_refused(self, dns, rerank_server):
        dns.add("rr.test", "127.0.0.1")
        dns.add("other.test", "127.0.0.1")
        with pinned_httpx_client(_base(rerank_server)) as client:
            with pytest.raises(SSRFError):
                client.get(_base(rerank_server, "other.test") + "/x")
            with pytest.raises(SSRFError):
                client.get(f"https://rr.test:{rerank_server.server_address[1]}/x")
        assert rerank_server.hits == []

    def test_redirects_are_returned(self, dns, rerank_server):
        dns.add("rr.test", "127.0.0.1")
        rerank_server.redirect_to = "/elsewhere"
        with pinned_httpx_client(_base(rerank_server)) as client:
            assert client.post(_base(rerank_server) + "/x").status_code == 307
        assert rerank_server.hits == ["/x"]

    def test_connection_goes_through_the_pinned_backend(self, dns, monkeypatch):
        dns.add_sequence("pin.test", ["8.8.8.8"], ["127.0.0.1"])
        import httpcore

        seen = []

        def record(self, host, port, **kwargs):
            seen.append((host, port))
            raise httpcore.ConnectError("offline test")

        monkeypatch.setattr(httpcore.SyncBackend, "connect_tcp", record)
        with pinned_httpx_client("https://pin.test/") as client:
            with pytest.raises(httpx.ConnectError):
                client.get("https://pin.test/x")
        assert seen == [("8.8.8.8", 443)]
        assert dns.count("pin.test") == 1

    def test_https_verifies_the_host_name(self, dns, monkeypatch):
        import ssl
        import tempfile
        from pathlib import Path

        monkeypatch.setenv(OUTBOUND_ALLOW_ENV, "127.0.0.1/32")
        with tempfile.TemporaryDirectory() as tmp:
            cert, key = _self_signed(Path(tmp), "secure.test")
            srv = _QuietServer(("127.0.0.1", 0), _RerankHandler)
            srv.redirect_to = None
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(cert, key)
            srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
            _start(srv)
            try:
                port = srv.server_address[1]
                dns.add("secure.test", "127.0.0.1")
                dns.add("wrong.test", "127.0.0.1")
                with pinned_httpx_client(
                    f"https://secure.test:{port}", verify=cert
                ) as client:
                    assert (
                        client.post(f"https://secure.test:{port}/x").status_code == 200
                    )
                with pinned_httpx_client(
                    f"https://wrong.test:{port}", verify=cert
                ) as client:
                    with pytest.raises(httpx.ConnectError):
                        client.post(f"https://wrong.test:{port}/x")
            finally:
                srv.shutdown()
                srv.server_close()

    def test_self_check_failure_refuses(self, dns, monkeypatch):
        dns.add("rr.test", "8.8.8.8")
        monkeypatch.setattr(outbound, "_httpx_pinning_works", lambda: False)
        with pytest.raises(SSRFError):
            pinned_httpx_client("http://rr.test/")
