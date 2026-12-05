"""Model calls made off the caller's thread must still see the caller's contextvars.

Several code paths hand a model call to another thread:

- ``Agent.stream()`` iterates the LLM response on a background worker thread.
  Callbacks that litellm fires while the stream is consumed (success/usage
  logging) are triggered from that thread.
- ``LiteLLMEmbedder.aembed`` / ``aembed_batch`` and ``LiteLLMReranker.arerank``
  run the synchronous litellm call in the default executor.

A bare ``threading.Thread`` starts with an empty context, and
``loop.run_in_executor`` does not copy the caller's context either. Either way,
code on the other thread reads every ``ContextVar`` at its default instead of
the value the caller set (a request/run id, a per-request setting, ...).

Each test sets a ContextVar in the caller, observes it from code that runs on
the other thread, and checks both that the code really ran on another thread
(so the test cannot pass because the thread hop disappeared) and that it saw
the caller's value rather than the default.
"""

from __future__ import annotations

import asyncio
import contextvars
import threading
from unittest.mock import MagicMock, patch

import pytest

import agentic.llm.streaming as streaming_mod
from agentic.agent.agent import Agent
from agentic.knowledge.embedder.litellm import LiteLLMEmbedder
from agentic.knowledge.reranker.litellm import LiteLLMReranker

# Default is deliberately distinguishable from anything the tests set, so a
# failure reads as "the other thread got the default".
_request_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "test_request_id", default=None
)


def _observe(seen: dict) -> None:
    seen["value"] = _request_id.get()
    seen["thread"] = threading.get_ident()


def _assert_seen_on_other_thread(seen: dict, caller_thread: int, expected: str) -> None:
    assert "value" in seen, "the observation point never ran"
    assert seen["thread"] != caller_thread, (
        "the observed code ran on the calling thread; this test no longer "
        "exercises the thread boundary it was written for"
    )
    assert seen["value"] == expected, (
        f"code on the other thread saw {seen['value']!r}, not the caller's "
        f"{expected!r}: the thread was not started in a copy of the caller's context"
    )


def _chunk(content: str) -> MagicMock:
    chunk = MagicMock()
    chunk.choices = [MagicMock()]
    chunk.choices[0].delta = MagicMock()
    chunk.choices[0].delta.content = content
    chunk.choices[0].delta.reasoning_content = None
    chunk.choices[0].delta.tool_calls = None
    chunk.choices[0].finish_reason = None
    chunk.usage = None
    return chunk


def _consume(gen) -> None:
    while True:
        try:
            next(gen)
        except StopIteration:
            return


def test_stream_success_callback_sees_callers_contextvar():
    """A callback fired while the stream is consumed sees the caller's value.

    The stubbed response mimics litellm's stream wrapper: once the last chunk
    has been consumed it fires the success callback from the thread that is
    iterating the stream, which in ``Agent.stream()`` is the worker thread.
    """
    seen: dict = {}

    def success_callback() -> None:
        _observe(seen)

    def fake_stream(**_kwargs):
        yield _chunk("Hello")
        yield _chunk(" world")
        success_callback()

    with patch("agentic.agent.agent.litellm") as mock_litellm:
        mock_litellm.completion.side_effect = fake_stream
        token = _request_id.set("req-stream-123")
        try:
            chunks = list(Agent(system_prompt="You are helpful").stream("Hello"))
        finally:
            _request_id.reset(token)

    assert "".join(c for c in chunks if isinstance(c, str)) == "Hello world"
    _assert_seen_on_other_thread(seen, threading.get_ident(), "req-stream-123")


def test_stream_worker_sees_callers_contextvar(mock_litellm_streaming, monkeypatch):
    """``accumulate_stream`` itself runs in the caller's context."""
    seen: dict = {}
    real_accumulate = streaming_mod.accumulate_stream

    def spy(*args, **kwargs):
        _observe(seen)
        return real_accumulate(*args, **kwargs)

    monkeypatch.setattr(streaming_mod, "accumulate_stream", spy)

    token = _request_id.set("req-accumulate-456")
    try:
        _consume(Agent(system_prompt="You are helpful").stream("Hello"))
    finally:
        _request_id.reset(token)

    _assert_seen_on_other_thread(seen, threading.get_ident(), "req-accumulate-456")


@pytest.mark.parametrize("method", ["aembed", "aembed_batch"])
def test_async_embed_sees_callers_contextvar(monkeypatch, method):
    seen: dict = {}

    def fake_embed_batch(texts):
        _observe(seen)
        return [[0.0] for _ in texts]

    embedder = LiteLLMEmbedder(model="text-embedding-3-small")
    monkeypatch.setattr(embedder, "embed_batch", fake_embed_batch)

    async def call():
        _request_id.set("req-embed-789")
        if method == "aembed":
            return await embedder.aembed("hello")
        return await embedder.aembed_batch(["hello"])

    asyncio.run(call())

    _assert_seen_on_other_thread(seen, threading.get_ident(), "req-embed-789")


def test_async_rerank_sees_callers_contextvar(monkeypatch):
    seen: dict = {}

    def fake_rerank(query, documents, top_n=None):
        _observe(seen)
        return []

    reranker = LiteLLMReranker(model="cohere/rerank-v3.5")
    monkeypatch.setattr(reranker, "rerank", fake_rerank)

    async def call():
        _request_id.set("req-rerank-012")
        return await reranker.arerank("q", ["doc"])

    asyncio.run(call())

    _assert_seen_on_other_thread(seen, threading.get_ident(), "req-rerank-012")
