"""A caller's provider keys for one run (agentic.llm.provider_keys).

Inside ``provider_keys_scope`` every model call agentic makes to a covered
provider carries the scope's key, whatever key the Agent, embedder or
reranker was built with; nothing falls back to that other key. Keys never
show in a repr, an error text, a tool result or a log record. Every HTTP
request is intercepted at ``httpx.Client.send`` / ``httpx.AsyncClient.send``.
No network.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import pickle
import threading
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

import agentic.llm
from agentic import Agent
from agentic.agent.tools import BuiltinTool
from agentic.execution.status import ExecutionStatus
from agentic.knowledge.embedder.litellm import LiteLLMEmbedder
from agentic.knowledge.reranker.litellm import LiteLLMReranker
from agentic.knowledge.retrieval.tree_search import TreeSearchAlgorithm
from agentic.llm.provider_keys import (
    REDACTED,
    ProviderKeys,
    current_provider_keys,
    install_log_redaction,
    provider_keys_scope,
    redact,
    scoped_key_for_model,
)
from agentic.llm.routing import api_key_kwargs

# Obviously fake keys.
RUN_KEY = "sk-test-run-key-0000000000000000"
RUN_KEY_ANTHROPIC = "sk-test-run-key-anthropic-000000"
PROJECT_KEY = "sk-test-project-key-1111111111111"
ENV_KEY = "sk-test-env-key-22222222222222222"


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", ENV_KEY)
    monkeypatch.setenv("ANTHROPIC_API_KEY", ENV_KEY)
    monkeypatch.setenv("COHERE_API_KEY", ENV_KEY)


def _chat_completion(content: str = "hello") -> dict:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-4o",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content},
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def _bearer(request: httpx.Request) -> str | None:
    value = request.headers.get("authorization")
    if value and value.lower().startswith("bearer "):
        return value[7:]
    return request.headers.get("x-api-key")


class _Wire:
    """Every request litellm sends, answered by ``respond`` (a chat completion
    by default, an SSE stream when the request asks for one)."""

    def __init__(self):
        self.requests: list[httpx.Request] = []
        self.respond = None

    def keys(self) -> list[str | None]:
        return [_bearer(r) for r in self.requests]

    def send(self, request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and "/models" in str(request.url):
            # A model registry agentic reads at first use; not a model call.
            return httpx.Response(200, json={"data": []}, request=request)
        self.requests.append(request)
        if self.respond is not None:
            return self.respond(request)
        body = json.loads(request.content or b"{}")
        if "/embeddings" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "data": [
                        {"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}
                    ],
                    "model": "text-embedding-3-small",
                    "usage": {"prompt_tokens": 1, "total_tokens": 1},
                },
                request=request,
            )
        if body.get("stream"):
            chunk = {
                "id": "chatcmpl-1",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": body.get("model", "m"),
                "choices": [
                    {"index": 0, "delta": {"content": "hello"}, "finish_reason": "stop"}
                ],
            }
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode(),
                request=request,
            )
        return httpx.Response(200, json=_chat_completion(), request=request)


@pytest.fixture
def wire():
    w = _Wire()

    def send(self, request, *args, **kwargs):
        return w.send(request)

    async def asend(self, request, *args, **kwargs):
        return w.send(request)

    with (
        patch.object(httpx.Client, "send", send),
        patch.object(httpx.AsyncClient, "send", asend),
    ):
        yield w


def _run(coro):
    """Run ``coro`` on a fresh loop in the current context. Not asyncio.run,
    which leaves the thread with no current event loop for later tests."""
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


# ===== ProviderKeys =====


def test_repr_names_providers_only():
    keys = ProviderKeys({"openai": RUN_KEY})
    assert RUN_KEY not in repr(keys)
    assert RUN_KEY not in str(keys)
    assert "openai" in repr(keys)


def test_cannot_be_pickled_and_deepcopy_keeps_the_object():
    keys = ProviderKeys({"openai": RUN_KEY})
    with pytest.raises(TypeError):
        pickle.dumps(keys)
    assert copy.deepcopy(keys) is keys
    assert copy.copy(keys) is keys


def test_is_immutable():
    keys = ProviderKeys({"openai": RUN_KEY})
    with pytest.raises(AttributeError):
        keys._keys = {}


@pytest.mark.parametrize(
    "bad", [{"openai": ""}, {"openai": "   "}, {"": RUN_KEY}, {"openai": 3}]
)
def test_rejects_empty_or_non_string_entries(bad):
    with pytest.raises(ValueError) as raised:
        ProviderKeys(bad)
    assert RUN_KEY not in str(raised.value)


def test_provider_names_are_normalized_and_google_covers_gemini():
    keys = ProviderKeys({" OpenAI ": RUN_KEY, "google": RUN_KEY_ANTHROPIC})
    assert keys.providers == frozenset({"openai", "google"})
    assert keys.key_for_provider("openai") == RUN_KEY
    assert keys.key_for_provider("gemini") == RUN_KEY_ANTHROPIC
    assert keys.key_for_provider("vertex_ai") == RUN_KEY_ANTHROPIC
    assert keys.key_for_provider("anthropic") is None


def test_the_llm_package_exports_the_scope():
    assert agentic.llm.provider_keys_scope is provider_keys_scope
    assert agentic.llm.ProviderKeys is ProviderKeys


# ===== The scope =====


def test_scope_is_set_inside_and_reset_after():
    assert current_provider_keys() is None
    with provider_keys_scope({"openai": RUN_KEY}) as keys:
        assert current_provider_keys() is keys
        assert scoped_key_for_model("gpt-4o") == RUN_KEY
    assert current_provider_keys() is None
    assert scoped_key_for_model("gpt-4o") is None


@pytest.mark.parametrize("empty", [None, {}])
def test_an_empty_scope_changes_nothing(empty):
    with provider_keys_scope({"openai": RUN_KEY}):
        with provider_keys_scope(empty):
            assert scoped_key_for_model("gpt-4o") == RUN_KEY


def test_an_inner_scope_replaces_the_outer_one():
    with provider_keys_scope({"openai": RUN_KEY}):
        with provider_keys_scope({"anthropic": RUN_KEY_ANTHROPIC}):
            assert scoped_key_for_model("gpt-4o") is None
            assert (
                scoped_key_for_model("anthropic/claude-sonnet-4-5") == RUN_KEY_ANTHROPIC
            )
        assert scoped_key_for_model("gpt-4o") == RUN_KEY


@pytest.mark.parametrize(
    "model",
    ["gpt-4o", "openai/gpt-4o", "openai/responses/gpt-5", "text-embedding-3-small"],
)
def test_covered_models_resolve_to_the_scope_key(model):
    with provider_keys_scope({"openai": RUN_KEY}):
        assert scoped_key_for_model(model) == RUN_KEY


def test_the_scope_follows_copied_contexts_into_threads_and_tasks():
    seen = {}

    def in_thread():
        seen["thread"] = scoped_key_for_model("gpt-4o")

    async def in_task():
        return scoped_key_for_model("gpt-4o")

    import contextvars

    with provider_keys_scope({"openai": RUN_KEY}):
        t = threading.Thread(target=contextvars.copy_context().run, args=(in_thread,))
        t.start()
        t.join()
        seen["task"] = _run(in_task())

    assert seen == {"thread": RUN_KEY, "task": RUN_KEY}


def test_a_scope_closed_from_another_context_still_unregisters_its_keys():
    """A generator that opened the scope may be finalized in another context
    (another thread's): closing it must not raise, and its keys stop being
    redacted."""
    import contextvars

    def gen():
        with provider_keys_scope({"openai": RUN_KEY}):
            yield redact(RUN_KEY)

    g = gen()
    ctx = contextvars.copy_context()
    assert ctx.run(next, g) == REDACTED
    g.close()  # in this context, not the one that opened it
    assert redact(RUN_KEY) == RUN_KEY
    assert current_provider_keys() is None


# ===== api_key_kwargs: the scope key wins =====


def test_api_key_kwargs_prefers_the_scope_key_over_an_explicit_one():
    with provider_keys_scope({"openai": RUN_KEY}):
        assert api_key_kwargs("gpt-4o", PROJECT_KEY) == {"api_key": RUN_KEY}
        assert api_key_kwargs("gpt-4o", None) == {"api_key": RUN_KEY}
        # A provider the scope does not name keeps its key.
        assert api_key_kwargs("anthropic/claude-sonnet-4-5", PROJECT_KEY) == {
            "api_key": PROJECT_KEY
        }
        assert api_key_kwargs("anthropic/claude-sonnet-4-5", None) == {}


def test_the_scope_covers_openai_like_providers(monkeypatch):
    monkeypatch.delenv("LYCEUM_API_KEY", raising=False)
    with provider_keys_scope({"lyceum": RUN_KEY}):
        assert api_key_kwargs("lyceum/z-ai/glm-5.3-flash", None) == {"api_key": RUN_KEY}


# ===== The agent loop =====


@pytest.mark.parametrize("streaming", [True, False], ids=["stream", "no-stream"])
def test_agent_run_sends_the_scope_key_not_its_own(monkeypatch, wire, streaming):
    monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", str(streaming).lower())
    agent = Agent(model="gpt-4o", system_prompt="test", api_key=PROJECT_KEY)

    with provider_keys_scope({"openai": RUN_KEY}):
        output = agent.run("hi")

    assert output.status == ExecutionStatus.COMPLETED, output.error
    assert wire.keys() and set(wire.keys()) == {RUN_KEY}


def test_agent_stream_sends_the_scope_key(wire):
    agent = Agent(model="gpt-4o", system_prompt="test", api_key=PROJECT_KEY)
    with provider_keys_scope({"openai": RUN_KEY}):
        gen = agent.stream("hi")
        while True:
            try:
                next(gen)
            except StopIteration:
                break
    assert wire.keys() and set(wire.keys()) == {RUN_KEY}


def test_agent_run_outside_the_scope_is_unchanged(wire):
    Agent(model="gpt-4o", system_prompt="test", api_key=PROJECT_KEY).run("hi")
    assert set(wire.keys()) == {PROJECT_KEY}


def test_a_rejected_scope_key_fails_the_run_and_is_not_retried_with_another_key(
    monkeypatch, wire
):
    """No fallback: a 401 for the caller's key ends the run. The agent's own
    key and the env key are never tried, and the error names no key."""
    monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "false")

    def reject(request):
        return httpx.Response(
            401,
            json={
                "error": {
                    "message": f"Incorrect API key provided: {_bearer(request)}",
                    "type": "invalid_request_error",
                    "code": "invalid_api_key",
                }
            },
            request=request,
        )

    wire.respond = reject
    agent = Agent(model="gpt-4o", system_prompt="test", api_key=PROJECT_KEY)
    with provider_keys_scope({"openai": RUN_KEY}):
        output = agent.run("hi")

    assert output.status == ExecutionStatus.FAILED
    assert wire.keys() and set(wire.keys()) == {RUN_KEY}
    assert RUN_KEY not in output.error
    assert REDACTED in output.error


def _openai_rate_limited_anthropic_answers(wire):
    def respond(request):
        if "api.openai.com" in str(request.url):
            return httpx.Response(
                429,
                json={"error": {"message": "slow down", "type": "rate_limit_error"}},
                request=request,
            )
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-5",
                "content": [{"type": "text", "text": "hello"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
            request=request,
        )

    wire.respond = respond


def test_a_fallback_model_of_a_covered_provider_gets_the_scope_key(monkeypatch, wire):
    """An agent with a key of its own may move to a fallback model of another
    provider when the scope covers that provider: the scope's key goes there."""
    monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "false")
    _openai_rate_limited_anthropic_answers(wire)
    agent = Agent(model="gpt-4o", system_prompt="test", api_key=PROJECT_KEY)

    with provider_keys_scope({"openai": RUN_KEY, "anthropic": RUN_KEY_ANTHROPIC}):
        output = agent.run(
            "hi", fallback_model="anthropic/claude-sonnet-4-5", max_steps=3
        )

    assert output.status == ExecutionStatus.COMPLETED, output.error
    by_host = {(r.url.host, _bearer(r)) for r in wire.requests}
    assert by_host == {
        ("api.openai.com", RUN_KEY),
        ("api.anthropic.com", RUN_KEY_ANTHROPIC),
    }


def test_a_fallback_model_of_an_uncovered_provider_is_still_skipped(monkeypatch, wire):
    monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "false")
    agent = Agent(model="gpt-4o", system_prompt="test", api_key=PROJECT_KEY)
    with provider_keys_scope({"openai": RUN_KEY}):
        assert agent._may_fall_back_to("anthropic/claude-sonnet-4-5") is False
    with provider_keys_scope({"openai": RUN_KEY, "anthropic": RUN_KEY_ANTHROPIC}):
        assert agent._may_fall_back_to("anthropic/claude-sonnet-4-5") is True


def test_a_tool_error_quoting_the_key_reaches_the_model_redacted(monkeypatch, wire):
    """A tool's error text goes to the model and into events: a key of the
    scope in it is replaced."""
    monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "false")
    sent_bodies: list[dict] = []
    calls = {"n": 0}

    def respond(request):
        sent_bodies.append(json.loads(request.content))
        calls["n"] += 1
        if calls["n"] == 1:
            body = _chat_completion("")
            body["choices"][0]["finish_reason"] = "tool_calls"
            body["choices"][0]["message"] = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": "{}"},
                    }
                ],
            }
            return httpx.Response(200, json=body, request=request)
        return httpx.Response(200, json=_chat_completion("done"), request=request)

    wire.respond = respond

    def failing_handler(args, ctx):
        raise RuntimeError(f"upstream said: bad key {RUN_KEY}")

    tool = BuiltinTool(
        name="lookup",
        description="Look something up",
        input_schema={"type": "object", "properties": {}},
        handler=failing_handler,
    )
    agent = Agent(model="gpt-4o", system_prompt="test")
    with provider_keys_scope({"openai": RUN_KEY}):
        output = agent.run("hi", tools={"lookup": tool})

    assert output.status == ExecutionStatus.COMPLETED, output.error
    second = json.dumps(sent_bodies[1])
    assert RUN_KEY not in second
    assert REDACTED in second
    assert all(RUN_KEY not in json.dumps(tc.to_dict()) for tc in output.tool_calls)


# ===== Embedder, reranker, tree search =====


def test_embedder_sends_the_scope_key(wire):
    embedder = LiteLLMEmbedder(model="text-embedding-3-small", api_key=PROJECT_KEY)
    with provider_keys_scope({"openai": RUN_KEY}):
        embedder.embed("hello")
    assert set(wire.keys()) == {RUN_KEY}


def test_embedder_with_its_own_api_base_keeps_its_own_key():
    embedder = LiteLLMEmbedder(
        model="openai/text-embedding-3-small",
        api_key=PROJECT_KEY,
        api_base="https://embeddings.example/v1",
    )
    with provider_keys_scope({"openai": RUN_KEY}):
        assert embedder._api_key_for_call() == PROJECT_KEY


def test_reranker_sends_the_scope_key():
    reranker = LiteLLMReranker(model="cohere/rerank-v3.5", api_key=PROJECT_KEY)
    fake = MagicMock()
    fake.results = [{"index": 0, "relevance_score": 0.9}]
    with patch("litellm.rerank", return_value=fake) as rerank:
        with provider_keys_scope({"cohere": RUN_KEY}):
            reranker.rerank("q", ["doc"])
    assert rerank.call_args.kwargs["api_key"] == RUN_KEY


def test_reranker_with_its_own_api_base_keeps_its_own_key():
    reranker = LiteLLMReranker(
        model="cohere/rerank-v3.5",
        api_key=PROJECT_KEY,
        api_base="https://rr.example/v1",
    )
    fake = MagicMock()
    fake.results = [{"index": 0, "relevance_score": 0.9}]
    with patch("litellm.rerank", return_value=fake) as rerank:
        with provider_keys_scope({"cohere": RUN_KEY}):
            reranker.rerank("q", ["doc"])
    assert rerank.call_args.kwargs["api_key"] == PROJECT_KEY


def test_tree_search_sends_the_scope_key():
    resp = MagicMock()
    resp.choices = [MagicMock(message=MagicMock(content='["d0"]'))]
    mock = AsyncMock(return_value=resp)
    with patch("litellm.acompletion", new=mock):
        with provider_keys_scope({"openai": RUN_KEY}):
            _run(
                TreeSearchAlgorithm().select_documents(
                    query="q",
                    toc_records=[{"doc_name": "Doc", "structure": []}],
                    config={"retrieval_model": "gpt-4o"},
                )
            )
    assert mock.await_args.kwargs["api_key"] == RUN_KEY


# ===== Redaction =====


def test_redact_replaces_active_keys_only_while_the_scope_is_open():
    text = f"failed with {RUN_KEY}"
    assert redact(text) == text
    with provider_keys_scope({"openai": RUN_KEY}):
        assert redact(text) == f"failed with {REDACTED}"
        assert redact(None) is None
        assert redact(["a"]) == ["a"]
    assert redact(text) == text


def test_redact_holds_while_any_scope_with_the_key_is_open():
    with provider_keys_scope({"openai": RUN_KEY}):
        with provider_keys_scope({"openai": RUN_KEY}):
            pass
        assert redact(RUN_KEY) == REDACTED


def test_log_records_are_redacted(caplog):
    install_log_redaction()
    install_log_redaction()  # idempotent
    log = logging.getLogger("agentic.tests.provider_keys")
    with caplog.at_level(logging.INFO, logger="agentic.tests.provider_keys"):
        with provider_keys_scope({"openai": RUN_KEY}):
            log.info("calling with %s", RUN_KEY)
            try:
                raise RuntimeError(f"bad key {RUN_KEY}")
            except RuntimeError:
                log.exception("failed")
    text = caplog.text
    assert RUN_KEY not in text
    assert text.count(REDACTED) >= 2
