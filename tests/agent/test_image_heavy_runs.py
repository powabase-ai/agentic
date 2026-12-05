"""A run whose knowledge-search tool returns page images keeps its task.

Each search returns text plus an inline base64 page image. Measuring those
images by their encoded size estimated two searches at millions of tokens, so
compaction and truncation fired on a context the provider billed at ~100k, the
run's question was dropped, and the model answered something else or looped.
These tests drive the real loop with the provider call stubbed out.
"""

from __future__ import annotations

import base64
import itertools
import json
import struct
import zlib
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agentic import Agent
from agentic.agent import compaction
from agentic.agent.tools import BuiltinTool
from agentic.execution.context import ExecutionContext

_MODEL = "anthropic/claude-haiku-4-5"  # 200k window
_QUESTION = (
    "Which clauses in the supplier agreements limit our liability, "
    "and up to what amount?"
)
_SEARCHES = 20
_IMAGE_BYTES = 300_000
# An A4 page rendered at 150 dpi.
_PAGE = (1240, 1754)


def _png_header(width: int, height: int) -> bytes:
    ihdr = struct.pack(">II", width, height) + bytes([8, 6, 0, 0, 0])
    crc = struct.pack(">I", zlib.crc32(b"IHDR" + ihdr))
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + ihdr + crc


# 33 header bytes encode to 44 base64 characters with no padding, so a tag and
# filler can follow and the payload is still one base64 string.
_PAGE_HEADER_B64 = base64.b64encode(_png_header(*_PAGE)).decode()


def _page_image_url(i: int) -> str:
    return (
        "data:image/png;base64," + _PAGE_HEADER_B64 + f"IMG{i:02d}" + "A" * _IMAGE_BYTES
    )


def _search_tool() -> BuiltinTool:
    def handler(args, ctx):
        i = int(args["i"])
        return [
            {"type": "text", "text": f"[page {i}] " + "clause text " * 120},
            {"type": "image_url", "image_url": {"url": _page_image_url(i)}},
        ]

    return BuiltinTool(
        name="knowledge_search",
        description="Search the knowledge base",
        input_schema={"type": "object", "properties": {"i": {"type": "integer"}}},
        handler=handler,
    )


def _usage(prompt_tokens: int | None):
    if prompt_tokens is None:
        return None
    return SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=5,
        total_tokens=prompt_tokens + 5,
    )


def _tool_call(i: int, prompt_tokens: int | None):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=None,
                    role="assistant",
                    tool_calls=[
                        SimpleNamespace(
                            id=f"call_{i}",
                            type="function",
                            function=SimpleNamespace(
                                name="knowledge_search",
                                arguments=json.dumps({"i": i}),
                            ),
                        )
                    ],
                ),
                finish_reason="tool_calls",
            )
        ],
        usage=_usage(prompt_tokens),
    )


def _text(content: str, prompt_tokens: int | None = 10):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=content, role="assistant", tool_calls=None
                ),
                finish_reason="stop",
            )
        ],
        usage=_usage(prompt_tokens),
    )


def _is_compaction_call(messages) -> bool:
    last = messages[-1]
    return last.get("role") == "user" and (
        last.get("content") == compaction.COMPACTION_INSTRUCTION
    )


def _image_tags(messages) -> list[str]:
    tags = []
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "image_url":
                    payload = block["image_url"]["url"].split(",", 1)[1]
                    tags.append(payload[len(_PAGE_HEADER_B64) :][:5])
    return tags


def _has_question(messages) -> bool:
    return any(
        m.get("role") == "user" and m.get("content") == _QUESTION for m in messages
    )


def _provider_count(messages) -> int:
    """What the stub provider reports as prompt tokens: the heuristic, which
    is the closest stand-in for a real tokenizer the tests have."""
    return compaction.estimate_token_count(messages)


class _Provider:
    """Stub for ``litellm.completion``: ``searches`` tool calls, then an
    answer. Records every agent call and every compaction call. With
    ``fail_at`` set, the agent call with that index raises ``error`` once.
    ``report`` gives the prompt tokens reported for a request (None: the
    provider reports no usage)."""

    def __init__(
        self,
        fail_at: int | None = None,
        error: Exception | None = None,
        report=_provider_count,
        searches: int = _SEARCHES,
    ):
        self.agent_calls: list[list[dict]] = []
        self.compaction_calls: list[list[dict]] = []
        self.raised = False
        self._issued = 0
        self._fail_at = fail_at
        self._error = error
        self._report = report
        self._searches = searches

    def __call__(self, **kwargs):
        messages = kwargs["messages"]
        if _is_compaction_call(messages):
            self.compaction_calls.append(messages)
            return _text("<summary>Searched several pages so far.</summary>")
        self.agent_calls.append(messages)
        if not self.raised and len(self.agent_calls) - 1 == self._fail_at:
            self.raised = True
            raise self._error
        reported = self._report(messages)
        if self._issued < self._searches:
            self._issued += 1
            return _tool_call(self._issued - 1, reported)
        return _text("The liability cap is ...", reported)


def _run(provider: _Provider):
    events: list[dict] = []
    with (
        patch("litellm.completion", side_effect=provider),
        patch.dict("os.environ", {"AGENT_LLM_STREAMING_ENABLED": "false"}),
    ):
        agent = Agent(model=_MODEL, system_prompt="Answer from the knowledge base.")
        output = agent.run(
            _QUESTION,
            tools={"knowledge_search": _search_tool()},
            context=ExecutionContext(on_event=events.append),
            max_steps=_SEARCHES + 5,
        )
    return output, events


@pytest.fixture(autouse=True)
def _default_image_budget(monkeypatch):
    monkeypatch.delenv("AGENT_MAX_INLINE_IMAGE_BYTES", raising=False)


def test_twenty_image_searches_do_not_trigger_compaction():
    provider = _Provider()
    output, events = _run(provider)

    assert output.status.is_success()
    assert len(provider.agent_calls) == _SEARCHES + 1
    assert not provider.compaction_calls
    kinds = {e["type"] for e in events}
    assert not kinds & {"proactive_compact", "compaction", "reactive_compact"}
    final = provider.agent_calls[-1]
    assert _has_question(final)
    # 20 x 300 KB is well under the default byte budget: every image is sent.
    assert _image_tags(final) == [f"IMG{i:02d}" for i in range(_SEARCHES)]


def test_byte_budget_drops_oldest_images_from_the_request(monkeypatch):
    monkeypatch.setenv("AGENT_MAX_INLINE_IMAGE_BYTES", "1000000")
    provider = _Provider()
    output, events = _run(provider)

    assert output.status.is_success()
    final = provider.agent_calls[-1]
    assert _image_tags(final) == ["IMG17", "IMG18", "IMG19"]
    assert compaction.inline_image_bytes(final) <= 1_000_000
    assert _has_question(final)
    assert all(
        compaction.inline_image_bytes(c) <= 1_000_000 for c in provider.agent_calls
    )
    assert any(e["type"] == "inline_images_removed" for e in events)
    # Tool structure is intact: every call is answered.
    assert sum(1 for m in final if m.get("role") == "tool") == _SEARCHES


def test_question_survives_compaction_after_tool_steps():
    # A genuinely small window: the run outgrows it every few searches, and the
    # compaction after each tool step summarizes the history.
    provider = _Provider()
    with patch("agentic.agent.agent.get_context_threshold", return_value=12_000):
        output, events = _run(provider)

    assert output.status.is_success()
    assert any(e["type"] == "compaction" for e in events)
    assert provider.compaction_calls
    # Every request the model saw carries the question, verbatim.
    assert all(_has_question(c) for c in provider.agent_calls)
    assert all(_has_question(c) for c in provider.compaction_calls)


def test_question_survives_proactive_compaction():
    # Small at the check before each model call, roomy at the check after each
    # tool step, so the compaction that runs is the proactive one.
    provider = _Provider()
    checks = itertools.count()

    def threshold(*args, **kwargs):
        return 12_000 if next(checks) % 2 == 0 else 10**9

    with patch("agentic.agent.agent.get_context_threshold", side_effect=threshold):
        output, events = _run(provider)

    assert output.status.is_success()
    assert any(e["type"] == "proactive_compact" and e["succeeded"] for e in events)
    assert all(_has_question(c) for c in provider.agent_calls)
    assert all(_has_question(c) for c in provider.compaction_calls)


def test_question_survives_reactive_truncation():
    from litellm.exceptions import ContextWindowExceededError

    provider = _Provider(
        fail_at=10,
        error=ContextWindowExceededError(
            message="prompt is too long", model=_MODEL, llm_provider="anthropic"
        ),
    )
    # The window is roomy until the provider refuses the request at step 11;
    # from then on it is small, so the reactive path's truncation target (half
    # the threshold) is genuinely below the ~25k history. Compaction makes no
    # progress, so the deterministic truncation runs.
    with (
        patch(
            "agentic.agent.agent.compact_messages",
            side_effect=lambda messages, **kw: messages,
        ),
        patch(
            "agentic.agent.agent.get_context_threshold",
            side_effect=lambda *a, **k: 12_000 if provider.raised else 10**9,
        ),
    ):
        output, events = _run(provider)

    assert output.status.is_success()
    truncs = [e for e in events if e["type"] == "reactive_truncate"]
    assert truncs and truncs[0]["succeeded"]
    assert all(_has_question(c) for c in provider.agent_calls)


class TestRunRequest:
    """The message pinned through compaction is the user message that started
    the run, not whatever user-role message happens to be newest."""

    def test_string_input(self):
        from agentic.agent.agent import _run_request

        assert _run_request("hi") == {"role": "user", "content": "hi"}

    def test_list_input_skips_loop_written_user_messages(self):
        from agentic.agent.agent import _build_tool_message, _run_request

        _, images = _build_tool_message(
            "c1",
            [
                {"type": "text", "text": "page"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}},
            ],
        )
        question = {"role": "user", "content": "what does page 3 say?"}
        history = [
            {"role": "user", "content": "an earlier question"},
            {"role": "assistant", "content": "an earlier answer"},
            question,
            {"role": "assistant", "content": None, "tool_calls": []},
            images,
            {"role": "user", "content": "Continue.", "_injected": True},
        ]
        assert _run_request(history) is question

    def test_list_input_without_a_user_message(self):
        from agentic.agent.agent import _run_request

        assert _run_request([{"role": "assistant", "content": "x"}]) is None


class TestUsageAnchoredDecisions:
    """Threshold decisions count what was sent as the provider reported it."""

    def test_reported_usage_drives_the_proactive_decision(self):
        # The provider prices every request at 150k (as it might a history of
        # large images); the heuristic sees only a few thousand tokens.
        provider = _Provider(report=lambda messages: 150_000, searches=2)
        checks = itertools.count()

        def threshold(*args, **kwargs):
            # Small before each model call, roomy after each tool step, so the
            # proactive check is the one that decides.
            return 100_000 if next(checks) % 2 == 0 else 10**9

        with patch("agentic.agent.agent.get_context_threshold", side_effect=threshold):
            output, events = _run(provider)

        assert output.status.is_success()
        proactive = [e for e in events if e["type"] == "proactive_compact"]
        assert proactive, "the reported 150k is over the 100k threshold"
        first = proactive[0]
        assert first["step"] == 2  # step 1 had no usage yet
        assert first["succeeded"]
        # The decision used reported usage plus the estimate of the one
        # search appended since, not the heuristic for the whole history.
        assert 150_005 < first["tokens_before"] < 150_005 + 10_000
        step2_history = provider.compaction_calls[0][:-1]
        assert compaction.estimate_token_count(step2_history) < 20_000

    def test_anchor_is_dropped_after_compaction(self):
        # Reported usage is over the threshold after the first search, so the
        # check after that tool step compacts. The compacted history has never
        # been sent: the next decision must not reuse the stale 150k, or it
        # would compact again at once.
        provider = _Provider(
            report=lambda messages: (
                150_000 if any(m.get("role") == "tool" for m in messages) else 2_000
            ),
            searches=2,
        )
        with patch("agentic.agent.agent.get_context_threshold", return_value=100_000):
            output, events = _run(provider)

        assert output.status.is_success()
        compactions = [e for e in events if e["type"] == "compaction"]
        assert [e["step"] for e in compactions] == [2]
        assert not [e for e in events if e["type"] == "proactive_compact"]

    def test_no_usage_reported_falls_back_to_the_heuristic(self):
        provider = _Provider(report=lambda messages: None)
        output, events = _run(provider)

        assert output.status.is_success()
        assert not provider.compaction_calls
        kinds = {e["type"] for e in events}
        assert not kinds & {"proactive_compact", "compaction"}

    def test_no_usage_on_a_small_window_still_compacts_on_the_heuristic(self):
        provider = _Provider(report=lambda messages: None)
        with patch("agentic.agent.agent.get_context_threshold", return_value=12_000):
            output, events = _run(provider)

        assert output.status.is_success()
        assert any(e["type"] == "compaction" for e in events)
        assert all(_has_question(c) for c in provider.agent_calls)
