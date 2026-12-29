"""API call block: what it sends and what it returns, against a local server
on 127.0.0.1 (admitted through AGENTIC_OUTBOUND_ALLOW). The shapes match the
block's earlier httpx-based version, which workflows depend on."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import pytest

from agentic.outbound import OUTBOUND_ALLOW_ENV
from agentic.workflow.block import BlockInput
from agentic.workflow.blocks import api_call
from agentic.workflow.blocks.api_call import APICallBlock
from tests.outbound.test_hardening import _Drip


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _handle(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        parts = urlsplit(self.path)
        self.server.hits.append(
            {
                "method": self.command,
                "path": parts.path,
                "query": parts.query,
                "body": body,
                "headers": dict(self.headers),
            }
        )
        if parts.path == "/text":
            payload, ctype = "Zürich".encode(), "text/plain"
        elif parts.path == "/latin1":
            payload, ctype = (
                "Zürich".encode("latin-1"),
                "text/plain; charset=ISO-8859-1",
            )
        elif parts.path == "/json-as-text":
            payload, ctype = '{"city": "Zürich"}'.encode(), "text/plain"
        elif parts.path == "/redirect":
            self.send_response(302)
            self.send_header("Location", "/elsewhere")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        elif parts.path == "/big":
            payload, ctype = b"x" * (api_call.MAX_RESPONSE_BYTES + 1), "text/plain"
        else:
            payload, ctype = b'{"ok": true}', "application/json"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("X-Custom-Header", "v")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = _handle


@pytest.fixture
def srv(monkeypatch):
    monkeypatch.setenv(OUTBOUND_ALLOW_ENV, "127.0.0.1/32")
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.daemon_threads = True
    server.hits = []
    threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
    ).start()
    yield server
    server.shutdown()
    server.server_close()


def _run(srv, path="/json", **config):
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    block = APICallBlock(config={"url": base + path, **config})
    return asyncio.run(block.execute(BlockInput()))


def test_response_header_names_are_lower_case(srv):
    out = _run(srv)
    assert out.data["headers"]["x-custom-header"] == "v"
    assert out.data["headers"]["content-type"] == "application/json"
    assert all(name == name.lower() for name in out.data["headers"])


def test_json_response_is_parsed(srv):
    out = _run(srv)
    assert out.status == "success"
    assert out.data["output"] == {"ok": True}
    assert out.data["status_code"] == 200


def test_text_without_charset_is_utf8(srv):
    assert _run(srv, "/text").data["output"] == "Zürich"


def test_text_with_a_charset_uses_it(srv):
    assert _run(srv, "/latin1").data["output"] == "Zürich"


def test_json_in_a_text_response_is_read_as_utf8(srv):
    assert _run(srv, "/json-as-text").data["output"] == {"city": "Zürich"}


def test_params_are_encoded_like_httpx(srv):
    _run(srv, params={"active": True, "off": False, "x": None, "n": 1, "l": [1, 2]})
    assert srv.hits[0]["query"] == "active=true&off=false&x=&n=1&l=1&l=2"


def test_params_replace_a_query_in_the_url(srv):
    _run(srv, "/json?a=1", params={"b": "2"})
    assert srv.hits[0]["query"] == "b=2"


def test_query_in_the_url_is_kept_without_params(srv):
    _run(srv, "/json?a=1")
    assert srv.hits[0]["query"] == "a=1"


def test_params_as_a_table(srv):
    table = [{"cells": {"Key": "q", "Value": "v"}}]
    _run(srv, params=table)
    assert srv.hits[0]["query"] == "q=v"


def test_json_body_is_compact_utf8_with_json_content_type(srv):
    _run(srv, method="POST", body={"name": "Zürich", "n": [1, 2]})
    hit = srv.hits[0]
    assert hit["method"] == "POST"
    assert hit["body"] == '{"name":"Zürich","n":[1,2]}'.encode()
    assert hit["headers"]["Content-Type"] == "application/json"


def test_json_body_keeps_a_content_type_the_author_set(srv):
    _run(
        srv,
        method="PUT",
        body='{"k": 1}',
        headers={"content-type": "application/vnd.x+json"},
    )
    headers = {k.lower(): v for k, v in srv.hits[0]["headers"].items()}
    assert headers["content-type"] == "application/vnd.x+json"


def test_string_body_is_sent_as_is(srv):
    _run(srv, method="POST", body="plain Zürich")
    assert srv.hits[0]["body"] == "plain Zürich".encode()


@pytest.mark.parametrize("method", ["get", "DELETE", "patch"])
def test_method(srv, method):
    _run(srv, method=method)
    assert srv.hits[0]["method"] == method.upper()


def test_redirect_is_returned_not_followed(srv):
    out = _run(srv, "/redirect")
    assert out.data["status_code"] == 302
    assert out.data["headers"]["location"] == "/elsewhere"
    assert [h["path"] for h in srv.hits] == ["/redirect"]


def test_response_larger_than_the_cap_is_an_error(srv):
    out = _run(srv, "/big")
    assert out.status == "error"
    assert "larger than" in out.error


@pytest.mark.parametrize(
    "value, seconds",
    [(None, 30), ("", 30), ("abc", 30), (-5, 30), (2500, 2.5), (10**9, 300)],
)
def test_timeout_is_milliseconds_and_capped(monkeypatch, value, seconds):
    seen = {}

    def fake_safe_request(method, url, **kwargs):
        seen.update(kwargs)
        raise RuntimeError("stop")

    monkeypatch.setattr(api_call, "safe_request", fake_safe_request)
    config = {"url": "http://example.test/"}
    if value is not None:
        config["timeout"] = value
    asyncio.run(APICallBlock(config=config).execute(BlockInput()))
    assert seen["timeout"] == pytest.approx(seconds)
    assert seen["total_timeout"] == pytest.approx(seconds)


def test_timeout_bounds_the_whole_request(monkeypatch):
    monkeypatch.setenv(OUTBOUND_ALLOW_ENV, "127.0.0.1/32")
    drip = _Drip(seconds=10)
    try:
        block = APICallBlock(
            config={"url": f"http://127.0.0.1:{drip.port}/", "timeout": 1000}
        )
        start = time.monotonic()
        out = asyncio.run(block.execute(BlockInput()))
        assert out.status == "error"
        assert time.monotonic() - start < 3
    finally:
        drip.close()


def test_body_is_json_encoded_once(srv):
    # A JSON string body is parsed, then sent as JSON (not double-encoded).
    _run(srv, method="POST", body='{"a": 1}')
    assert json.loads(srv.hits[0]["body"]) == {"a": 1}
