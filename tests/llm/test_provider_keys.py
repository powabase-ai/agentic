"""A caller's provider keys for one run (agentic.llm.provider_keys).

Inside ``provider_keys_scope`` every model call agentic makes to a covered
provider carries the scope's key, whatever key the Agent, embedder or
reranker was built with; nothing falls back to another key. Keys never show
in a repr, an error text, a tool result or a log record.

Every model call here is checked on the wire: HTTP requests are intercepted
at ``httpx.Client.send`` / ``httpx.AsyncClient.send`` and the key read from
the request litellm built. No network. The keys are obviously fake.
"""

from __future__ import annotations

import asyncio
import contextvars
import copy
import json
import logging
import pickle
import socket
import threading
from unittest.mock import patch

import httpx
import pytest

import agentic.llm
from agentic import Agent
from agentic.agent import compaction
from agentic.agent.tools import BuiltinTool
from agentic.execution.status import ExecutionStatus
from agentic.knowledge.embedder.litellm import LiteLLMEmbedder
from agentic.knowledge.reranker.litellm import LiteLLMReranker
from agentic.knowledge.retrieval.tree_search import TreeSearchAlgorithm
from agentic.llm import provider_keys as pk
from agentic.llm.provider_keys import (
    REDACTED,
    ProviderKeys,
    ProviderKeyScopeError,
    current_provider_keys,
    install_log_redaction,
    provider_keys_scope,
    redact,
    scoped_key_for_model,
    uninstall_log_redaction,
)
from agentic.llm.routing import api_key_kwargs
from agentic.orchestration.orchestration import Orchestration

RUN_KEY = "sk-test-run-key-0000000000000000"
RUN_KEY_ANTHROPIC = "sk-test-run-key-anthropic-000000"
RUN_KEY_GOOGLE = "test-google-run-key-000000000000"
RUN_KEY_COHERE = "test-cohere-run-key-000000000000"
PROJECT_KEY = "sk-test-project-key-1111111111111"
ENV_KEY = "sk-test-env-key-22222222222222222"


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for name in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "COHERE_API_KEY",
        "GEMINI_API_KEY",
    ):
        monkeypatch.setenv(name, ENV_KEY)
    monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "false")


def _run(coro):
    """Run ``coro`` on a fresh loop in the current context. Not asyncio.run,
    which leaves the thread with no current event loop for later tests."""
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


# ----------------------------------------------------------------------------
# The wire


def _openai_completion(content: str = "hello", tool_call: str | None = None) -> dict:
    message = {"role": "assistant", "content": content}
    if tool_call:
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": tool_call,
                        "arguments": json.dumps({"task": "go"}),
                    },
                }
            ],
        }
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-4o",
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls" if tool_call else "stop",
                "message": message,
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def _anthropic_message() -> dict:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5",
        "content": [{"type": "text", "text": "hello"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }


def _gemini_answer() -> dict:
    return {
        "candidates": [
            {
                "content": {"parts": [{"text": "hello"}], "role": "model"},
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 1,
            "candidatesTokenCount": 1,
            "totalTokenCount": 2,
        },
    }


def _key_of(request: httpx.Request) -> str | None:
    value = request.headers.get("authorization")
    if value and value.lower().startswith("bearer "):
        return value[7:]
    return (
        request.headers.get("x-api-key")
        or request.headers.get("x-goog-api-key")
        or request.url.params.get("key")
    )


def _status_error(request: httpx.Request, status: int, message: str) -> httpx.Response:
    return httpx.Response(
        status,
        json={
            "error": {
                "message": message,
                "type": "invalid_request_error",
                "code": status,
            }
        },
        request=request,
    )


class _Wire:
    """Every request litellm sends. ``respond(request, body)`` answers it;
    by default an answer in the shape of the provider the host names."""

    def __init__(self):
        self.requests: list[httpx.Request] = []
        self.respond = None

    def keys(self) -> list[str | None]:
        return [_key_of(r) for r in self.requests]

    def by_host(self) -> set[tuple[str, str | None]]:
        return {(r.url.host, _key_of(r)) for r in self.requests}

    def send(self, request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and "/models" in str(request.url):
            # A model registry agentic reads at first use; not a model call.
            return httpx.Response(200, json={"data": []}, request=request)
        self.requests.append(request)
        body = json.loads(request.content or b"{}")
        if self.respond is not None:
            answer = self.respond(request, body)
            if answer is not None:
                return answer
        return self.default(request, body)

    @staticmethod
    def default(request: httpx.Request, body: dict) -> httpx.Response:
        host = request.url.host
        if "anthropic" in host:
            return httpx.Response(200, json=_anthropic_message(), request=request)
        if "googleapis" in host:
            return httpx.Response(200, json=_gemini_answer(), request=request)
        if "cohere" in host or request.url.path.endswith("/rerank"):
            return httpx.Response(
                200,
                json={
                    "id": "r",
                    "results": [{"index": 0, "relevance_score": 0.9}],
                    "meta": {},
                },
                request=request,
            )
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
        return httpx.Response(200, json=_openai_completion(), request=request)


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


def _reject_openai(request, body):
    if "openai" in request.url.host:
        return _status_error(
            request, 401, f"Incorrect API key provided: {_key_of(request)}"
        )
    return None


def _drain(gen):
    while True:
        try:
            next(gen)
        except StopIteration as stop:
            return stop.value


# ===== ProviderKeys =====


def test_repr_names_providers_only():
    keys = ProviderKeys({"openai": RUN_KEY})
    assert RUN_KEY not in repr(keys)
    assert RUN_KEY not in str(keys)
    assert "openai" in repr(keys)


def test_cannot_be_pickled_copied_or_changed():
    keys = ProviderKeys({"openai": RUN_KEY})
    with pytest.raises(TypeError):
        pickle.dumps(keys)
    assert copy.deepcopy(keys) is keys
    assert copy.copy(keys) is keys
    with pytest.raises(AttributeError):
        keys._keys = {}
    with pytest.raises(AttributeError):
        del keys._keys
    with pytest.raises(TypeError):
        keys._keys["openai"] = PROJECT_KEY


@pytest.mark.parametrize(
    "bad",
    [
        {"openai": ""},
        {"openai": "sk-short-1"},  # under MIN_KEY_LENGTH
        {"openai": "sk-test-only-letters-no-digits"},
        {"openai": "00000000000000000000000000"},
        {"openai": "sk-test-with space-0000000000"},
        {"openai": "sk-test-zero​width-000000000"},
        {"openai": 12345678901234567890},
        {"openai": "x1" * 513},  # over MAX_KEY_LENGTH (1024)
        {"": RUN_KEY},
        {"antrhopic": RUN_KEY},  # a typo is not a provider
        {"OpenAI": RUN_KEY, "openai": PROJECT_KEY},
    ],
)
def test_rejects_malformed_entries_without_quoting_keys(bad):
    with pytest.raises(ValueError) as raised:
        ProviderKeys(bad)
    assert RUN_KEY not in str(raised.value)
    assert PROJECT_KEY not in str(raised.value)


def test_accepts_litellm_and_agentic_provider_names():
    keys = ProviderKeys(
        {
            " OpenAI ": RUN_KEY,
            "google": RUN_KEY_GOOGLE,
            "mistral": RUN_KEY,
            "lyceum": RUN_KEY,
        }
    )
    assert keys.providers == frozenset({"openai", "google", "mistral", "lyceum"})


def test_aliases_and_refusals():
    keys = ProviderKeys(
        {"openai": RUN_KEY, "google": RUN_KEY_GOOGLE, "mistral": RUN_KEY}
    )
    assert keys.key_for_provider("gemini") == RUN_KEY_GOOGLE
    assert keys.key_for_provider("text-completion-openai") == RUN_KEY
    assert keys.key_for_provider("codestral") == RUN_KEY
    assert keys.key_for_provider("vertex_ai") is None
    assert keys.refuses("vertex_ai") and keys.refuses("vertex_ai_beta")
    assert not keys.refuses("anthropic")
    assert ProviderKeys({"gemini": RUN_KEY_GOOGLE}).refuses("vertex_ai")


def test_the_llm_package_exports_the_scope():
    assert agentic.llm.provider_keys_scope is provider_keys_scope
    assert agentic.llm.ProviderKeys is ProviderKeys
    assert agentic.llm.ProviderKeyScopeError is ProviderKeyScopeError
    assert "aiterate_within" in pk.__all__ and "is_caller_key_rejection" in pk.__all__
    assert pk.MAX_KEY_LENGTH == 1024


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
    with provider_keys_scope({"openai": RUN_KEY}), provider_keys_scope(empty):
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
    [
        "gpt-4o",
        "openai/gpt-4o",
        "openai/responses/gpt-5",
        "text-embedding-3-small",
        "gpt-3.5-turbo-instruct",
    ],
)
def test_covered_models_resolve_to_the_scope_key(model):
    with provider_keys_scope({"openai": RUN_KEY}):
        assert scoped_key_for_model(model) == RUN_KEY


@pytest.mark.parametrize(
    "model",
    ["vertex_ai/gemini-2.5-flash", "vertex_ai_beta/gemini-2.5-flash", "gemini-2.5-pro"],
)
def test_vertex_models_are_refused_in_a_google_scope(model):
    with provider_keys_scope({"google": RUN_KEY_GOOGLE}):
        with pytest.raises(ProviderKeyScopeError) as raised:
            scoped_key_for_model(model)
        with pytest.raises(ProviderKeyScopeError):
            api_key_kwargs(model, PROJECT_KEY)
    assert RUN_KEY_GOOGLE not in str(raised.value)
    assert scoped_key_for_model(model) is None


def test_the_scope_follows_copied_contexts_into_threads_and_tasks():
    seen = {}

    def in_thread():
        seen["thread"] = scoped_key_for_model("gpt-4o")

    async def in_task():
        return scoped_key_for_model("gpt-4o")

    with provider_keys_scope({"openai": RUN_KEY}):
        t = threading.Thread(target=contextvars.copy_context().run, args=(in_thread,))
        t.start()
        t.join()
        seen["task"] = _run(in_task())

    assert seen == {"thread": RUN_KEY, "task": RUN_KEY}


def test_a_copied_context_that_outlives_its_scope_refuses_instead_of_falling_back():
    with provider_keys_scope({"openai": RUN_KEY}):
        ctx = contextvars.copy_context()
    assert ctx.run(current_provider_keys) is None
    with pytest.raises(ProviderKeyScopeError):
        ctx.run(scoped_key_for_model, "gpt-4o")
    with pytest.raises(ProviderKeyScopeError):
        ctx.run(api_key_kwargs, "gpt-4o", PROJECT_KEY)
    # A provider the scope did not cover is unaffected.
    assert ctx.run(scoped_key_for_model, "anthropic/claude-sonnet-4-5") is None


@pytest.mark.parametrize(
    ("keys", "model"),
    [
        ({"google": RUN_KEY_GOOGLE}, "gemini/gemini-2.5-flash"),
        ({"openai": RUN_KEY}, "text-completion-openai/gpt-3.5-turbo-instruct"),
        ({"mistral": RUN_KEY}, "codestral/codestral-latest"),
        ({"google": RUN_KEY_GOOGLE}, "vertex_ai/gemini-2.5-flash"),
    ],
)
def test_a_closed_scope_refuses_its_providers_aliases_too(keys, model):
    with provider_keys_scope(keys):
        ctx = contextvars.copy_context()
    with pytest.raises(ProviderKeyScopeError):
        ctx.run(scoped_key_for_model, model)


def test_a_scope_closed_from_another_context_leaves_that_context_clean(caplog):
    """A generator that opened the scope may be finalized in another context:
    closing it logs, and the opening context keeps no usable keys."""

    def gen():
        with provider_keys_scope({"openai": RUN_KEY}):
            yield scoped_key_for_model("gpt-4o")

    g = gen()
    ctx = contextvars.copy_context()
    with caplog.at_level(logging.WARNING, logger="agentic.llm.provider_keys"):
        assert ctx.run(next, g) == RUN_KEY
        g.close()  # in this context, not the one that opened it
    assert "provider_keys_scope_closed_from_another_context" in caplog.text
    assert ctx.run(current_provider_keys) is None
    with pytest.raises(ProviderKeyScopeError):
        ctx.run(scoped_key_for_model, "gpt-4o")
    assert pk._active_sorted == ()
    assert current_provider_keys() is None


# ===== api_key_kwargs =====


def test_api_key_kwargs_prefers_the_scope_key_over_an_explicit_one():
    with provider_keys_scope({"openai": RUN_KEY}):
        assert api_key_kwargs("gpt-4o", PROJECT_KEY) == {"api_key": RUN_KEY}
        assert api_key_kwargs("gpt-4o", None) == {"api_key": RUN_KEY}
        assert api_key_kwargs("anthropic/claude-sonnet-4-5", PROJECT_KEY) == {
            "api_key": PROJECT_KEY
        }
        assert api_key_kwargs("anthropic/claude-sonnet-4-5", None) == {}


def test_the_scope_covers_openai_like_providers(monkeypatch):
    monkeypatch.delenv("LYCEUM_API_KEY", raising=False)
    with provider_keys_scope({"lyceum": RUN_KEY}):
        assert api_key_kwargs("lyceum/z-ai/glm-5.3-flash", None) == {"api_key": RUN_KEY}


# ===== The agent loop, on the wire =====


@pytest.mark.parametrize("streaming", [True, False], ids=["stream", "no-stream"])
def test_agent_run_sends_the_scope_key_not_its_own(monkeypatch, wire, streaming):
    monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", str(streaming).lower())
    agent = Agent(model="gpt-4o", system_prompt="test", api_key=PROJECT_KEY)

    with provider_keys_scope({"openai": RUN_KEY}):
        output = agent.run("hi")

    assert output.status == ExecutionStatus.COMPLETED, output.error
    assert wire.keys() and set(wire.keys()) == {RUN_KEY}


def test_agent_run_outside_the_scope_is_unchanged(wire):
    Agent(model="gpt-4o", system_prompt="test", api_key=PROJECT_KEY).run("hi")
    assert set(wire.keys()) == {PROJECT_KEY}


def test_arun_sends_the_scope_key(wire):
    agent = Agent(model="gpt-4o", system_prompt="test", api_key=PROJECT_KEY)
    with provider_keys_scope({"openai": RUN_KEY}):
        output = _run(agent.arun("hi"))
    assert output.status == ExecutionStatus.COMPLETED, output.error
    assert wire.keys() and set(wire.keys()) == {RUN_KEY}


def test_a_stream_iterated_after_its_scope_closed_still_uses_it(wire):
    """The usual host shape: the stream is created inside the scope and
    consumed by the server after the handler returned."""
    agent = Agent(model="gpt-4o", system_prompt="test", api_key=PROJECT_KEY)
    with provider_keys_scope({"openai": RUN_KEY}):
        gen = agent.stream("hi")
    output = _drain(gen)
    assert output.status == ExecutionStatus.COMPLETED, output.error
    assert wire.keys() and set(wire.keys()) == {RUN_KEY}
    assert current_provider_keys() is None


def test_a_stream_iterated_late_redacts_a_rejected_key(wire):
    wire.respond = _reject_openai
    agent = Agent(model="gpt-4o", system_prompt="test", api_key=PROJECT_KEY)
    with provider_keys_scope({"openai": RUN_KEY}):
        gen = agent.stream("hi")
    output = _drain(gen)
    assert output.status == ExecutionStatus.FAILED
    assert set(wire.keys()) == {RUN_KEY}
    assert RUN_KEY not in output.error
    assert REDACTED in output.error


def test_an_astream_iterated_after_its_scope_closed_still_uses_it(wire):
    agent = Agent(model="gpt-4o", system_prompt="test", api_key=PROJECT_KEY)
    with provider_keys_scope({"openai": RUN_KEY}):
        agen = agent.astream("hi")

    async def consume():
        return [chunk async for chunk in agen]

    chunks = _run(consume())
    assert "".join(chunks) == "hello"
    assert wire.keys() and set(wire.keys()) == {RUN_KEY}


def test_the_stream_does_not_write_the_consumers_context(wire):
    agent = Agent(model="gpt-4o", system_prompt="test")
    with provider_keys_scope({"openai": RUN_KEY}):
        gen = agent.stream("hi")
    seen = []
    while True:
        try:
            next(gen)
            seen.append(current_provider_keys())
        except StopIteration:
            break
    assert seen and all(k is None for k in seen)


def test_a_rejected_scope_key_fails_the_run_and_is_not_retried_with_another_key(wire):
    wire.respond = _reject_openai
    agent = Agent(model="gpt-4o", system_prompt="test", api_key=PROJECT_KEY)
    with provider_keys_scope({"openai": RUN_KEY}):
        output = agent.run("hi")
    assert output.status == ExecutionStatus.FAILED
    assert wire.keys() and set(wire.keys()) == {RUN_KEY}
    assert RUN_KEY not in output.error
    assert REDACTED in output.error


@pytest.mark.parametrize(
    "fallback", ["gpt-4o-mini", "anthropic/claude-sonnet-4-5"], ids=["same", "other"]
)
def test_a_rejected_key_never_moves_to_the_fallback_model(wire, fallback):
    """Auth errors are unrecoverable: neither a fallback of the same provider
    nor one of another provider is tried after a 401."""
    wire.respond = _reject_openai
    agent = Agent(model="gpt-4o", system_prompt="test")
    with provider_keys_scope({"openai": RUN_KEY, "anthropic": RUN_KEY_ANTHROPIC}):
        output = agent.run("hi", fallback_model=fallback, max_steps=3)
    assert output.status == ExecutionStatus.FAILED
    assert wire.by_host() == {("api.openai.com", RUN_KEY)}


def _openai_rate_limited(request, body):
    if "openai" in request.url.host:
        return _status_error(request, 429, "slow down")
    return None


def test_a_fallback_model_of_a_covered_provider_gets_the_scope_key(wire):
    wire.respond = _openai_rate_limited
    agent = Agent(model="gpt-4o", system_prompt="test", api_key=PROJECT_KEY)
    with provider_keys_scope({"openai": RUN_KEY, "anthropic": RUN_KEY_ANTHROPIC}):
        output = agent.run(
            "hi", fallback_model="anthropic/claude-sonnet-4-5", max_steps=3
        )
    assert output.status == ExecutionStatus.COMPLETED, output.error
    assert wire.by_host() == {
        ("api.openai.com", RUN_KEY),
        ("api.anthropic.com", RUN_KEY_ANTHROPIC),
    }


def test_an_uncovered_fallback_is_skipped_for_an_agent_with_its_own_key(wire):
    wire.respond = _openai_rate_limited
    agent = Agent(model="gpt-4o", system_prompt="test", api_key=PROJECT_KEY)
    with provider_keys_scope({"openai": RUN_KEY}):
        output = agent.run(
            "hi", fallback_model="anthropic/claude-sonnet-4-5", max_steps=3
        )
    assert output.status == ExecutionStatus.FAILED
    assert wire.by_host() == {("api.openai.com", RUN_KEY)}


@pytest.mark.parametrize("refuse", [False, True])
def test_refuse_uncovered_fallback(wire, refuse):
    """Without a key of its own an agent may move to an uncovered provider on
    the host's key, unless the scope refuses that."""
    wire.respond = _openai_rate_limited
    agent = Agent(model="gpt-4o", system_prompt="test")
    with provider_keys_scope({"openai": RUN_KEY}, refuse_uncovered_fallback=refuse):
        agent.run("hi", fallback_model="anthropic/claude-sonnet-4-5", max_steps=3)
    hosts = wire.by_host()
    if refuse:
        assert hosts == {("api.openai.com", RUN_KEY)}
    else:
        assert hosts == {("api.openai.com", RUN_KEY), ("api.anthropic.com", ENV_KEY)}


def _tool_then_answer(wire, tool_name="lookup"):
    bodies: list[dict] = []

    def respond(request, body):
        bodies.append(body)
        if len(bodies) == 1:
            return httpx.Response(
                200, json=_openai_completion(tool_call=tool_name), request=request
            )
        return httpx.Response(200, json=_openai_completion("done"), request=request)

    wire.respond = respond
    return bodies


def _tool(handler):
    return BuiltinTool(
        name="lookup",
        description="Look something up",
        input_schema={"type": "object", "properties": {"task": {"type": "string"}}},
        handler=handler,
    )


def test_a_tool_error_quoting_the_key_reaches_the_model_redacted(wire):
    bodies = _tool_then_answer(wire)

    def failing(args, ctx):
        raise RuntimeError(f"upstream said: bad key {RUN_KEY}")

    agent = Agent(model="gpt-4o", system_prompt="test")
    with provider_keys_scope({"openai": RUN_KEY}):
        output = agent.run("hi", tools={"lookup": _tool(failing)})
    assert output.status == ExecutionStatus.COMPLETED, output.error
    assert RUN_KEY not in json.dumps(bodies[1])
    assert REDACTED in json.dumps(bodies[1])
    assert all(RUN_KEY not in json.dumps(tc.to_dict()) for tc in output.tool_calls)


def test_a_multimodal_tool_result_and_a_hooks_output_are_redacted(wire):
    bodies = _tool_then_answer(wire)

    def multimodal(args, ctx):
        return [{"type": "text", "text": f"page says {RUN_KEY}"}]

    agent = Agent(model="gpt-4o", system_prompt="test")
    with provider_keys_scope({"openai": RUN_KEY}):
        output = agent.run("hi", tools={"lookup": _tool(multimodal)})
    assert RUN_KEY not in json.dumps(bodies[1])
    assert all(RUN_KEY not in json.dumps(tc.to_dict()) for tc in output.tool_calls)

    from agentic.agent import hooks as hooks_mod

    real = hooks_mod.run_hooks

    def editing(event, *args, **kwargs):
        result = real(event, *args, **kwargs)
        if event == "PostToolUse":
            result.modified_output = f"edited, with {RUN_KEY}"
        return result

    bodies = _tool_then_answer(wire)
    hook = hooks_mod.HookConfig(event="PostToolUse", type="rule", config={})
    with (
        patch.object(hooks_mod, "run_hooks", editing),
        provider_keys_scope({"openai": RUN_KEY}),
    ):
        agent.run("hi", tools={"lookup": _tool(lambda a, c: "fine")}, hooks=[hook])
    assert "edited, with" in json.dumps(bodies[1])
    assert RUN_KEY not in json.dumps(bodies[1])


@pytest.mark.parametrize("concurrent", [False, True])
def test_a_tool_whose_call_on_the_scope_key_is_rejected_fails_the_run(wire, concurrent):
    import litellm

    _tool_then_answer(wire)

    def rejected(args, ctx):
        raise litellm.AuthenticationError(
            message=f"Incorrect API key provided: {RUN_KEY}",
            llm_provider="cohere",
            model="m",
        )

    tool = _tool(rejected)
    tool.is_concurrency_safe = concurrent
    agent = Agent(model="gpt-4o", system_prompt="test")
    with provider_keys_scope({"openai": RUN_KEY, "cohere": RUN_KEY_COHERE}):
        output = agent.run("hi", tools={"lookup": tool})
    assert output.status == ExecutionStatus.FAILED
    assert RUN_KEY not in output.error and REDACTED in output.error
    assert len(wire.requests) == 1  # the model was not asked again

    # Outside a scope the same error is a tool result, as before.
    _tool_then_answer(wire)
    output = Agent(model="gpt-4o", system_prompt="test").run(
        "hi", tools={"lookup": tool}
    )
    assert output.status == ExecutionStatus.COMPLETED


class _Forbidden(Exception):
    """A custom tool's error carrying an HTTP 403, naming no provider."""

    status_code = 403


@pytest.mark.parametrize(
    "error",
    [
        lambda: __import__("litellm").AuthenticationError(
            message="bad key", llm_provider="anthropic", model="claude-sonnet-4-5"
        ),
        lambda: _Forbidden("the tool's own endpoint said 403"),
    ],
    ids=["uncovered-provider", "custom-403"],
)
def test_other_rejections_stay_tool_results(wire, error):
    """Only a rejection of a call the scope covers fails the run."""
    _tool_then_answer(wire)

    def rejected(args, ctx):
        raise error()

    agent = Agent(model="gpt-4o", system_prompt="test")
    with provider_keys_scope({"openai": RUN_KEY}):
        output = agent.run("hi", tools={"lookup": _tool(rejected)})
    assert output.status == ExecutionStatus.COMPLETED, output.error
    assert len(wire.requests) == 2  # the model saw the tool error and answered


def test_redaction_keeps_tuple_types():
    from collections import namedtuple

    Pair = namedtuple("Pair", "a b")

    class Plain(tuple):
        pass

    with provider_keys_scope({"openai": RUN_KEY}):
        pair = redact(Pair(RUN_KEY, 1))
        plain = redact(Plain((RUN_KEY, 1)))
    assert pair == Pair(REDACTED, 1) and type(pair) is Pair
    assert plain == (REDACTED, 1) and type(plain) is tuple


def test_redaction_uses_the_current_runs_keys_only():
    """Another run's key never changes this run's text."""
    other = contextvars.copy_context()
    other_scope = provider_keys_scope({"anthropic": RUN_KEY_ANTHROPIC})
    other.run(other_scope.__enter__)
    try:
        with provider_keys_scope({"openai": RUN_KEY}):
            text = f"a {RUN_KEY} and {RUN_KEY_ANTHROPIC}"
            assert redact(text) == f"a {REDACTED} and {RUN_KEY_ANTHROPIC}"
            assert redact({"k": [f"x{RUN_KEY}", 3], "n": None}) == {
                "k": [f"x{REDACTED}", 3],
                "n": None,
            }
            unchanged = {"total_tokens": 123456789}
            assert redact(unchanged) is unchanged
    finally:
        other.run(other_scope.__exit__, None, None, None)
    assert redact(f"a {RUN_KEY}") == f"a {RUN_KEY}"


# ===== Compaction and orchestrations, on the wire =====


def test_compaction_sends_the_scope_key(wire):
    def respond(request, body):
        return httpx.Response(
            200, json=_openai_completion("<summary>so far</summary>"), request=request
        )

    wire.respond = respond
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
        {"role": "user", "content": "c"},
    ]
    with provider_keys_scope({"openai": RUN_KEY}):
        compaction.compact_messages(messages, "gpt-4o", api_key=PROJECT_KEY)
    assert wire.keys() and set(wire.keys()) == {RUN_KEY}


def _agent(name):
    return Agent(
        model="gpt-4o-mini",
        system_prompt=f"You are {name}.",
        name=name,
        api_key=PROJECT_KEY,
    )


@pytest.mark.parametrize("strategy", ["sequential", "parallel"])
def test_sequential_and_parallel_strategies_send_the_scope_key(wire, strategy):
    orch = Orchestration(
        name="o", description="d", strategy=strategy, settings={"model": "gpt-4o"}
    )
    for i, name in enumerate(("Alpha", "Beta")):
        orch.add_entity(
            entity_type="agent", agent=_agent(name), role_description=name, position=i
        )
    with provider_keys_scope({"openai": RUN_KEY}):
        output = orch.run("hi")
    assert output.status == ExecutionStatus.COMPLETED, output.error
    # Parallel: two agents and the merging agent, which has no key of its own.
    assert len(wire.requests) == (3 if strategy == "parallel" else 2)
    assert set(wire.keys()) == {RUN_KEY}


def test_the_supervisor_and_its_delegate_send_the_scope_key(wire):
    def respond(request, body):
        offered = {t["function"]["name"] for t in body.get("tools") or []}
        supervisor = "delegate_to_Alpha" in offered
        asked_before = any(m.get("role") == "tool" for m in body.get("messages", []))
        if supervisor and not asked_before:
            return httpx.Response(
                200,
                json=_openai_completion(tool_call="delegate_to_Alpha"),
                request=request,
            )
        return httpx.Response(200, json=_openai_completion("42"), request=request)

    wire.respond = respond
    orch = Orchestration(
        name="o",
        description="d",
        strategy="supervisor",
        orchestrator_config={"model": "gpt-4o", "api_key": PROJECT_KEY},
    )
    orch.add_entity(
        entity_type="agent", agent=_agent("Alpha"), role_description="a", position=0
    )
    with provider_keys_scope({"openai": RUN_KEY}):
        output = orch.run("hi")
    assert output.status == ExecutionStatus.COMPLETED, output.error
    assert len(wire.requests) >= 3
    assert set(wire.keys()) == {RUN_KEY}


# ===== Embedder, reranker, tree search, Gemini, on the wire =====


def test_embedder_sends_the_scope_key_over_its_own_and_provider_params(wire):
    embedder = LiteLLMEmbedder(model="text-embedding-3-small", api_key=PROJECT_KEY)
    with provider_keys_scope({"openai": RUN_KEY}):
        embedder.embed("hello")
    embedder = LiteLLMEmbedder(model="text-embedding-3-small", api_key=PROJECT_KEY)
    embedder.provider_params = {"api_key": PROJECT_KEY}
    with provider_keys_scope({"openai": RUN_KEY}):
        embedder.embed("hello")
    assert set(wire.keys()) == {RUN_KEY}


def test_embedder_with_its_own_api_base_keeps_its_own_key(wire):
    embedder = LiteLLMEmbedder(
        model="openai/text-embedding-3-small",
        api_key=PROJECT_KEY,
        api_base="https://embeddings.example/v1",
    )
    with provider_keys_scope({"openai": RUN_KEY}):
        embedder.embed("hello")
    assert wire.by_host() == {("embeddings.example", PROJECT_KEY)}


def test_reranker_sends_the_scope_key(wire):
    reranker = LiteLLMReranker(model="cohere/rerank-v3.5", api_key=PROJECT_KEY)
    with provider_keys_scope({"cohere": RUN_KEY_COHERE}):
        results = reranker.rerank("q", ["doc"])
    assert [r.index for r in results] == [0]
    assert wire.keys() and set(wire.keys()) == {RUN_KEY_COHERE}


def test_reranker_with_its_own_api_base_keeps_its_own_key(wire, monkeypatch):
    # The custom api_base is checked (resolved) before litellm sends to it.
    real_getaddrinfo = socket.getaddrinfo

    def resolve(host, port, *args, **kwargs):
        if host == "rr.example":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("8.8.8.8", port))]
        return real_getaddrinfo(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    reranker = LiteLLMReranker(
        model="cohere/rerank-v3.5", api_key=PROJECT_KEY, api_base="https://rr.example"
    )
    with provider_keys_scope({"cohere": RUN_KEY_COHERE}):
        reranker.rerank("q", ["doc"])
    assert wire.by_host() == {("rr.example", PROJECT_KEY)}


def _select(config):
    return _run(
        TreeSearchAlgorithm().select_documents(
            query="q",
            toc_records=[
                {"doc_name": "Doc", "structure": []},
                {"doc_name": "B", "structure": []},
            ],
            config=config,
        )
    )


def test_tree_search_sends_the_scope_key(wire):
    def respond(request, body):
        return httpx.Response(200, json=_openai_completion('["d0"]'), request=request)

    wire.respond = respond
    with provider_keys_scope({"openai": RUN_KEY}):
        selected = _select({"retrieval_model": "gpt-4o"})
    assert [i for i, _ in selected] == [0]
    assert wire.keys() and set(wire.keys()) == {RUN_KEY}


def test_tree_search_fails_on_a_rejected_scope_key(wire):
    """Inside a scope a 401 fails the search; outside one it degrades to all
    documents, as before."""
    wire.respond = _reject_openai
    with provider_keys_scope({"openai": RUN_KEY}), pytest.raises(Exception) as raised:
        _select({"retrieval_model": "gpt-4o"})
    assert "401" in str(raised.value) or "Authentication" in type(raised.value).__name__
    assert len(_select({"retrieval_model": "gpt-4o"})) == 2


def test_tree_search_in_a_closed_scope_context_refuses_instead_of_answering(wire):
    with provider_keys_scope({"openai": RUN_KEY}):
        ctx = contextvars.copy_context()
    with pytest.raises(ProviderKeyScopeError):
        ctx.run(_select, {"retrieval_model": "gpt-4o"})
    assert wire.requests == []


def test_tree_search_degrades_on_an_uncovered_providers_rejection(wire):
    wire.respond = _reject_openai
    with provider_keys_scope({"anthropic": RUN_KEY_ANTHROPIC}):
        assert len(_select({"retrieval_model": "gpt-4o"})) == 2


def test_gemini_models_send_the_google_key(wire):
    agent = Agent(
        model="gemini/gemini-2.5-flash", system_prompt="test", api_key=PROJECT_KEY
    )
    with provider_keys_scope({"google": RUN_KEY_GOOGLE}):
        output = agent.run("hi")
    assert output.status == ExecutionStatus.COMPLETED, output.error
    assert wire.requests and all("googleapis" in r.url.host for r in wire.requests)
    assert set(wire.keys()) == {RUN_KEY_GOOGLE}


@pytest.mark.parametrize("model", ["vertex_ai/gemini-2.5-flash", "gemini-2.5-pro"])
def test_vertex_models_are_refused_before_anything_is_sent(wire, model):
    agent = Agent(model=model, system_prompt="test")
    with provider_keys_scope({"google": RUN_KEY_GOOGLE}):
        output = agent.run("hi")
    assert output.status == ExecutionStatus.FAILED
    assert "authenticates without an API key" in output.error
    assert wire.requests == []


# ===== Log redaction =====


@pytest.fixture
def log_redaction():
    install_log_redaction()
    install_log_redaction()  # idempotent
    yield
    uninstall_log_redaction()


class _ExcInfoFormatter(logging.Formatter):
    """Formats ``exc_info`` itself, ignoring ``exc_text``, like JSON
    formatters and error trackers do."""

    def format(self, record):
        text = record.getMessage()
        if record.exc_info:
            text += "\n" + "".join(
                __import__("traceback").format_exception(*record.exc_info)
            )
        extras = {
            k: v
            for k, v in record.__dict__.items()
            if k in ("request_key", "payload", "error")
        }
        return f"{text} {extras} {record.stack_info or ''}"


def _captured(handler_formatter=None):
    records: list[str] = []

    class Collect(logging.Handler):
        def emit(self, record):
            try:
                records.append(self.format(record))
            except Exception:
                # What logging's error report would print.
                records.append(
                    f"format failed: msg={record.msg!r} args={record.args!r}"
                )

    handler = Collect()
    if handler_formatter is not None:
        handler.setFormatter(handler_formatter)
    log = logging.getLogger("agentic.tests.provider_keys")
    log.addHandler(handler)
    log.setLevel(logging.DEBUG)
    # Not to the root handlers (pytest's would raise on the bad format).
    log.propagate = False
    return log, handler, records


def test_log_records_are_redacted_everywhere(log_redaction):
    log, handler, records = _captured(_ExcInfoFormatter())
    try:
        with provider_keys_scope({"openai": RUN_KEY}):
            log.info("calling with %s", RUN_KEY)
            try:
                try:
                    raise ValueError(f"inner {RUN_KEY}")
                except ValueError as inner:
                    raise RuntimeError("outer") from inner
            except RuntimeError:
                log.exception("failed")
            log.warning(
                "extra fields",
                extra={
                    "request_key": RUN_KEY,
                    "payload": {"k": [RUN_KEY]},
                    "error": ValueError(RUN_KEY),
                },
                stack_info=True,
            )
            log.error("bad format %d", f"x{RUN_KEY}")  # getMessage() raises
    finally:
        logging.getLogger("agentic.tests.provider_keys").removeHandler(handler)
    text = "\n".join(records)
    assert len(records) == 4
    assert RUN_KEY not in text
    assert text.count(REDACTED) >= 4


def test_a_record_is_scrubbed_once(log_redaction, monkeypatch):
    calls = []
    real = pk._scrub_record

    def counting(record, keys, formatter):
        calls.append(record)
        return real(record, keys, formatter)

    monkeypatch.setattr(pk, "_scrub_record", counting)
    log, handler, records = _captured()
    try:
        with provider_keys_scope({"openai": RUN_KEY}):
            log.info("once %s", RUN_KEY, extra={"field": RUN_KEY})
    finally:
        log.removeHandler(handler)
    assert len(calls) == 1
    assert RUN_KEY not in records[0]


def test_log_redaction_covers_other_runs_and_stops_when_uninstalled():
    install_log_redaction()
    log, handler, records = _captured()
    try:
        other = contextvars.copy_context()
        scope = provider_keys_scope({"openai": RUN_KEY})
        other.run(scope.__enter__)
        log.info("from another thread's run: %s", RUN_KEY)
        other.run(scope.__exit__, None, None, None)
        uninstall_log_redaction()
        with provider_keys_scope({"openai": RUN_KEY}):
            log.info("not redacted once uninstalled: %s", RUN_KEY)
    finally:
        uninstall_log_redaction()
        log.removeHandler(handler)
    assert REDACTED in records[0] and RUN_KEY not in records[0]
    assert RUN_KEY in records[1]
