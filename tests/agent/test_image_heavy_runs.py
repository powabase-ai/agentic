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


def _run(
    provider: _Provider,
    *,
    tool: BuiltinTool | None = None,
    max_steps: int = _SEARCHES + 5,
    fallback_model: str | None = None,
):
    events: list[dict] = []
    with (
        patch("litellm.completion", side_effect=provider),
        patch.dict("os.environ", {"AGENT_LLM_STREAMING_ENABLED": "false"}),
    ):
        agent = Agent(model=_MODEL, system_prompt="Answer from the knowledge base.")
        output = agent.run(
            _QUESTION,
            tools={"knowledge_search": tool or _search_tool()},
            context=ExecutionContext(on_event=events.append),
            max_steps=max_steps,
            fallback_model=fallback_model,
        )
    return output, events


@pytest.fixture(autouse=True)
def _default_image_budget(monkeypatch):
    monkeypatch.delenv("AGENT_MAX_INLINE_IMAGE_BYTES", raising=False)
    monkeypatch.delenv("AGENT_MAX_IMAGES_PER_REQUEST", raising=False)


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


# --- Compaction calls stay within the image budget --------------------------


def test_compaction_after_tool_steps_is_sent_within_the_byte_budget(monkeypatch):
    # A summarization call is a provider request like any other: it must not
    # carry more inline image data than the real call would.
    # One 300 KB image fits the budget, so the request holds one image and the
    # text of every search; that outgrows a 5k window after a few searches,
    # by when the stored history holds several images.
    monkeypatch.setenv("AGENT_MAX_INLINE_IMAGE_BYTES", "500000")
    provider = _Provider()
    with patch("agentic.agent.agent.get_context_threshold", return_value=5_000):
        output, events = _run(provider)

    assert output.status.is_success()
    assert any(e["type"] == "compaction" for e in events)
    assert provider.compaction_calls
    assert all(
        compaction.inline_image_bytes(c) <= 500_000 for c in provider.compaction_calls
    )


def test_reactive_compaction_is_sent_within_the_byte_budget(monkeypatch):
    from litellm.exceptions import ContextWindowExceededError

    monkeypatch.setenv("AGENT_MAX_INLINE_IMAGE_BYTES", "1000000")
    provider = _Provider(
        fail_at=10,
        error=ContextWindowExceededError(
            message="prompt is too long", model=_MODEL, llm_provider="anthropic"
        ),
    )
    output, events = _run(provider)

    assert output.status.is_success()
    assert any(e["type"] == "reactive_compact" for e in events)
    # The stored history holds ten 300 KB images when the provider refuses the
    # request; the summarization call that follows carries at most the budget.
    assert len(provider.compaction_calls) == 1
    assert compaction.inline_image_bytes(provider.compaction_calls[0]) <= 1_000_000


class _CompactionRefused(_Provider):
    """A provider that fails every summarization call."""

    def __call__(self, **kwargs):
        if _is_compaction_call(kwargs["messages"]):
            self.compaction_calls.append(kwargs["messages"])
            raise RuntimeError("overloaded")
        return super().__call__(**kwargs)


def test_failed_compaction_is_a_failure_even_when_the_guard_removed_an_image(
    monkeypatch,
):
    # The summarization call is sent the size-limited history. When it fails,
    # that list comes back, and it estimates lower than the stored history
    # because placeholders replaced images. That is not progress: the breaker
    # must count the failure and stop after three, and the stored history must
    # keep its images.
    monkeypatch.setenv("AGENT_MAX_INLINE_IMAGE_BYTES", "500000")
    provider = _CompactionRefused()
    with patch("agentic.agent.agent.get_context_threshold", return_value=5_000):
        output, events = _run(provider)

    assert output.status.is_success()
    assert len(provider.compaction_calls) == 3
    assert _image_tags(output.messages) == [f"IMG{i:02d}" for i in range(_SEARCHES)]
    assert compaction.IMAGE_REMOVED_PLACEHOLDER not in json.dumps(output.messages)


# --- A request the provider refuses for its size -----------------------------

_TOO_LARGE = (
    'AnthropicException - {"type":"error","error":{"type":"request_too_large",'
    '"message":"Request exceeds the maximum allowed number of bytes."}}'
)
_MANY_IMAGES = (
    'AnthropicException - {"type":"error","error":{"type":"invalid_request_error",'
    '"message":"messages.3.content.1.image: image dimensions exceed the limit '
    'for many-image requests: 2000 pixels"}}'
)


def _bad_request(message: str) -> Exception:
    from litellm.exceptions import BadRequestError

    return BadRequestError(message=message, model=_MODEL, llm_provider="anthropic")


class _LimitedProvider(_Provider):
    """A provider with a request limit: it refuses any request, summarization
    calls included, that carries more than ``max_bytes`` of inline image data
    or more than ``max_images`` images. With ``then_refuse_all`` it refuses
    every request after the first refusal."""

    def __init__(
        self,
        max_bytes: int | None = None,
        max_images: int | None = None,
        then_refuse_all: bool = False,
        too_large=lambda: _bad_request(_TOO_LARGE),
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.refused: list[list[dict]] = []
        self._max_bytes = max_bytes
        self._max_images = max_images
        self._then_refuse_all = then_refuse_all
        self._too_large = too_large

    def __call__(self, **kwargs):
        messages = kwargs["messages"]
        too_large = (
            self._max_bytes is not None
            and compaction.inline_image_bytes(messages) > self._max_bytes
        )
        too_many = (
            self._max_images is not None
            and len(_image_tags(messages)) > self._max_images
        )
        if too_large or too_many or (self._then_refuse_all and self.refused):
            self.refused.append(messages)
            raise _bad_request(_MANY_IMAGES) if too_many else self._too_large()
        return super().__call__(**kwargs)


class TestRequestRefusedForItsSize:
    def test_retried_once_with_half_the_image_bytes(self):
        # 20 searches of 300 KB each stay under the default 20 MB budget, but
        # this provider takes 2 MB. Compaction would upload the refused
        # payload again and truncation works in tokens, where images are
        # cheap; the request is retried with fewer images instead.
        provider = _LimitedProvider(max_bytes=2_000_000)
        output, events = _run(provider)

        assert output.status.is_success()
        assert len(provider.refused) == 1
        sent = compaction.inline_image_bytes(provider.refused[0])
        refused_at = len(_image_tags(provider.refused[0]))
        # No summarization call, no truncation: the images were the problem.
        assert not provider.compaction_calls
        kinds = [e["type"] for e in events]
        assert "reactive_compact" not in kinds
        assert "reactive_truncate" not in kinds
        tightened = [e for e in events if e["type"] == "image_limit_tightened"]
        assert len(tightened) == 1
        assert tightened[0]["reason"] == "request_too_large"
        assert tightened[0]["max_bytes"] == sent // 2
        resets = [e for e in events if e["type"] == "step_reset"]
        assert [e["reason"] for e in resets] == ["request_too_large"]
        # The retry is the same step with the newest images only. (Accepted
        # call k carries k images, so the retry is accepted call `refused_at`.)
        retry = provider.agent_calls[refused_at]
        assert compaction.inline_image_bytes(retry) <= sent // 2
        kept = _image_tags(retry)
        assert kept == [
            f"IMG{i:02d}" for i in range(refused_at - len(kept), refused_at)
        ]
        assert _has_question(retry)
        # The tighter budget holds for the rest of the run: no second refusal.
        assert all(
            compaction.inline_image_bytes(c) <= sent // 2
            for c in provider.agent_calls[refused_at:]
        )
        assert len(provider.agent_calls) == _SEARCHES + 1
        assert "IMG19" in _image_tags(provider.agent_calls[-1])
        # Only the outgoing requests changed, not the history.
        assert _image_tags(output.messages) == [f"IMG{i:02d}" for i in range(_SEARCHES)]

    def test_a_second_refusal_falls_through_and_the_run_ends(self):
        # The provider refuses everything after its first refusal. Shedding
        # images is tried once, then the existing paths run and give up: a
        # bounded number of calls, not a loop.
        provider = _LimitedProvider(max_bytes=2_000_000, then_refuse_all=True)
        output, events = _run(provider)

        assert not output.status.is_success()
        assert "request_too_large" in (output.error or "")
        assert len([e for e in events if e["type"] == "image_limit_tightened"]) == 1
        assert any(e["type"] == "reactive_compact" for e in events)
        assert len(provider.refused) <= 6

    def test_nothing_to_shed_means_no_extra_retry(self):
        # The very first request carries no image: halving the image budget
        # cannot help, so the request is not sent again for that.
        provider = _LimitedProvider(max_bytes=-1)
        output, events = _run(provider)

        assert not output.status.is_success()
        assert not [e for e in events if e["type"] == "image_limit_tightened"]

    def test_retry_applies_with_the_configured_budget_turned_off(self, monkeypatch):
        monkeypatch.setenv("AGENT_MAX_INLINE_IMAGE_BYTES", "0")
        provider = _LimitedProvider(max_bytes=2_000_000)
        output, events = _run(provider)

        assert output.status.is_success()
        assert len(provider.refused) == 1


# Lyceum's answer to a body over its 16 MiB limit, as litellm raises it
# (measured 2026-12-08): a BadRequestError whose status_code is 413 when
# litellm built it from the response, 400 otherwise.
_LYCEUM_TOO_LARGE = (
    "LyceumException - Error code: 413 - {'error': {'message': 'request body "
    "too large', 'type': 'request_entity_too_large_error', 'param': None}}"
)


def _lyceum_413(with_response: bool) -> Exception:
    import httpx
    from litellm.exceptions import BadRequestError

    response = httpx.Response(
        413, request=httpx.Request("POST", "https://lyceum.test/chat/completions")
    )
    return BadRequestError(
        message=_LYCEUM_TOO_LARGE,
        model=_MODEL,
        llm_provider="lyceum",
        **({"response": response} if with_response else {}),
    )


def _pages_tool(pages_on_call: dict[int, int]) -> BuiltinTool:
    """A search whose call ``i`` returns ``pages_on_call.get(i, 0)`` page
    images in one result, after a line of text."""

    def handler(args, ctx):
        i = int(args["i"])
        n = pages_on_call.get(i, 0)
        return [
            {"type": "text", "text": f"[search {i}] {n} pages"},
            *[
                {"type": "image_url", "image_url": {"url": _page_image_url(p)}}
                for p in range(n)
            ],
        ]

    return BuiltinTool(
        name="knowledge_search",
        description="Search the knowledge base",
        input_schema={"type": "object", "properties": {"i": {"type": "integer"}}},
        handler=handler,
    )


class TestOneResultOverTheLimit:
    """The newest tool result alone carries more image bytes than the
    provider takes. Its images are the ones the guard otherwise never
    removes, so the request went out unchanged, the refusal was not retried
    with fewer images (halving the budget removed nothing), and the run
    failed in compaction and truncation, which re-sent the same images."""

    @pytest.mark.parametrize("with_response", [True, False])
    def test_a_413_is_retried_with_fewer_of_the_newest_images(self, with_response):
        # Search 0 returns text only; search 1 returns 10 pages of ~300 KB.
        provider = _LimitedProvider(
            max_bytes=2_000_000,
            searches=2,
            too_large=lambda: _lyceum_413(with_response),
        )
        output, events = _run(provider, tool=_pages_tool({1: 10}), max_steps=6)

        assert output.status.is_success(), output.error
        assert len(provider.refused) == 1
        assert len(_image_tags(provider.refused[0])) == 10
        assert not provider.compaction_calls
        kinds = [e["type"] for e in events]
        assert "reactive_compact" not in kinds
        tightened = [e for e in events if e["type"] == "image_limit_tightened"]
        assert [e["reason"] for e in tightened] == ["request_too_large"]
        retry = provider.agent_calls[-1]
        assert compaction.inline_image_bytes(retry) <= tightened[0]["max_bytes"]
        # The search's best matches, its first pages, are the ones kept.
        kept = _image_tags(retry)
        assert kept and kept == [f"IMG{p:02d}" for p in range(len(kept))]
        assert _has_question(retry)
        # The history keeps every image.
        assert len(_image_tags(output.messages)) == 10

    def test_parallel_results_keep_their_best_pages_alike(self):
        # Two searches in one step, 10 pages each. Both results are the
        # newest turn: the retry trims each from its end, so neither loses
        # its best pages to the other.
        class _Parallel(_LimitedProvider):
            def __call__(self, **kwargs):
                response = super().__call__(**kwargs)
                if self._issued == 1 and len(self.agent_calls) == 1:
                    calls = [
                        _tool_call(i, None).choices[0].message.tool_calls[0]
                        for i in (1, 2)
                    ]
                    response.choices[0].message.tool_calls = calls
                    self._issued = 2
                return response

        provider = _Parallel(
            max_bytes=4_000_000,
            searches=2,
            too_large=lambda: _lyceum_413(True),
        )
        output, events = _run(provider, tool=_pages_tool({1: 10, 2: 10}), max_steps=6)

        assert output.status.is_success(), output.error
        assert len(provider.refused) == 1
        assert len(_image_tags(provider.refused[0])) == 20
        retry = provider.agent_calls[-1]
        assert compaction.inline_image_bytes(retry) <= 3_100_000
        per_message = [
            _image_tags([m]) for m in retry if isinstance(m.get("content"), list)
        ]
        per_message = [tags for tags in per_message if tags]
        assert len(per_message) == 2
        first, second = per_message
        assert first == second == [f"IMG{p:02d}" for p in range(len(first))]
        assert len(first) >= 4


class TestImageCap:
    def test_cap_keeps_the_newest_images(self, monkeypatch):
        monkeypatch.setenv("AGENT_MAX_IMAGES_PER_REQUEST", "5")
        provider = _Provider()
        output, events = _run(provider)

        assert output.status.is_success()
        assert all(len(_image_tags(c)) <= 5 for c in provider.agent_calls)
        final = provider.agent_calls[-1]
        assert _image_tags(final) == [f"IMG{i:02d}" for i in range(15, 20)]
        assert _has_question(final)
        removed = [e for e in events if e["type"] == "inline_images_removed"]
        assert removed and removed[-1]["images_after"] == 5
        assert removed[-1]["images_before"] == _SEARCHES

    def test_no_cap_by_default(self):
        provider = _Provider()
        _run(provider)
        assert len(_image_tags(provider.agent_calls[-1])) == _SEARCHES

    def test_many_image_refusal_is_retried_at_the_provider_threshold(self):
        # A provider applies a stricter per-image limit to a request of more
        # than 20 images and refuses it; at 20 or fewer the limit is gone.
        searches = 24
        provider = _LimitedProvider(max_images=20, searches=searches)
        output, events = _run(provider, max_steps=searches + 5)

        assert output.status.is_success()
        assert len(provider.refused) == 1
        assert len(_image_tags(provider.refused[0])) == 21
        assert not provider.compaction_calls
        tightened = [e for e in events if e["type"] == "image_limit_tightened"]
        assert [(e["reason"], e["max_images"]) for e in tightened] == [
            ("too_many_images", 20)
        ]
        assert all(len(_image_tags(c)) <= 20 for c in provider.agent_calls)
        assert _image_tags(provider.agent_calls[-1]) == [
            f"IMG{i:02d}" for i in range(searches - 20, searches)
        ]
        assert len(provider.agent_calls) == searches + 1


# --- The usage anchor follows the request that was sent ----------------------

# What the area rule estimates for one page image of the size the search
# tool returns.
_PAGE_IMAGE_ESTIMATE = 2_900


def _text_tool(chars: int) -> BuiltinTool:
    def handler(args, ctx):
        return f"[page {int(args['i'])}] " + "x" * chars

    return BuiltinTool(
        name="knowledge_search",
        description="Search the knowledge base",
        input_schema={"type": "object", "properties": {"i": {"type": "integer"}}},
        handler=handler,
    )


class TestAnchorFollowsTheSentRequest:
    def test_image_guard_active_on_every_step_keeps_the_reported_count(
        self, monkeypatch
    ):
        # The provider prices a page image at 100 tokens; the heuristic says
        # 2,900. Once the byte budget is reached, every step replaces one more
        # image that was already sent. The count must stay on what the
        # provider reported, adjusted for the replaced image, and not fall
        # back to the heuristic for the whole history, which is over the
        # threshold here while the provider's count is not.
        monkeypatch.setenv("AGENT_MAX_INLINE_IMAGE_BYTES", "2200000")

        def report(messages):
            images = len(_image_tags(messages))
            return compaction.estimate_token_count(messages) - images * (
                _PAGE_IMAGE_ESTIMATE - 100
            )

        provider = _Provider(report=report)
        with patch("agentic.agent.agent.get_context_threshold", return_value=20_000):
            output, events = _run(provider)

        assert output.status.is_success()
        assert any(e["type"] == "inline_images_removed" for e in events)
        final = provider.agent_calls[-1]
        assert len(_image_tags(final)) == 7
        # The heuristic alone would have compacted: it is over the threshold.
        assert compaction.estimate_token_count(final) > 20_000
        assert report(final) < 20_000
        kinds = {e["type"] for e in events}
        assert not kinds & {"proactive_compact", "compaction", "reactive_compact"}
        assert not provider.compaction_calls

    def test_a_pruned_request_is_not_followed_by_an_unpruned_one(self):
        # The provider counts 90k more than the heuristic sees (tool schemas,
        # say). Pruning gets the request under the threshold. The pruned list
        # is what was sent, the history still holds the full results: the
        # next decision must see that those results are back, prune again,
        # and never send a request the provider would count over the
        # threshold.
        def report(messages):
            return compaction.estimate_token_count(messages) + 90_000

        provider = _Provider(report=report, searches=12)
        checks = itertools.count()

        def threshold(*args, **kwargs):
            # The check before each model call decides; the one after each
            # tool step is kept out of the way.
            return 100_000 if next(checks) % 2 == 0 else 10**9

        with patch("agentic.agent.agent.get_context_threshold", side_effect=threshold):
            output, events = _run(provider, tool=_text_tool(8_000))

        assert output.status.is_success()
        pruned_steps = [e["step"] for e in events if e["type"] == "proactive_compact"]
        assert pruned_steps, "the provider's count crosses the threshold"
        # From the first pruned request on, every request is pruned.
        assert pruned_steps == list(range(pruned_steps[0], 14))
        assert not provider.compaction_calls
        assert all(report(c) <= 100_000 for c in provider.agent_calls)

    def test_anchor_is_recorded_for_the_model_that_answered(self):
        # The first call is rate limited and the run falls back to another
        # model. The usage that model reports must anchor the next decision
        # for that model: 150k reported is over the 100k threshold, while the
        # heuristic sees a few thousand tokens.
        from litellm.exceptions import RateLimitError

        provider = _Provider(
            fail_at=0,
            error=RateLimitError(
                message="rate limited", model=_MODEL, llm_provider="anthropic"
            ),
            report=lambda messages: 150_000,
            searches=1,
        )
        with patch("agentic.agent.agent.get_context_threshold", return_value=100_000):
            output, events = _run(provider, fallback_model="openai/gpt-4o")

        assert output.status.is_success()
        assert any(e["type"] == "model_fallback" for e in events)
        assert [e["step"] for e in events if e["type"] == "compaction"] == [1]

    def test_proactive_event_reports_a_comparable_pair(self):
        provider = _Provider(report=lambda messages: 150_000, searches=2)
        checks = itertools.count()

        def threshold(*args, **kwargs):
            return 100_000 if next(checks) % 2 == 0 else 10**9

        with patch("agentic.agent.agent.get_context_threshold", side_effect=threshold):
            _, events = _run(provider)

        first = next(e for e in events if e["type"] == "proactive_compact")
        assert first["succeeded"]
        # The decision value is the provider's count; the compacted history
        # has never been sent, so its count is the heuristic.
        assert first["tokens_before"] > 150_000
        assert first["tokens_after"] < 1_000
        # The estimate pair is the heuristic on both sides.
        history = provider.compaction_calls[0][:-1]
        assert first["estimate_before"] == compaction.estimate_token_count(history)
        assert first["estimate_after"] == first["tokens_after"]
        assert first["estimate_after"] < first["estimate_before"] < 20_000


# --- The message pinned as the run's request ---------------------------------


class TestRunRequestAfterCompaction:
    def test_chained_compacted_history_pins_the_question_not_the_nudge(self):
        from agentic.agent.agent import _run_request

        question = {"role": "user", "content": "what does page 3 say?"}
        history = [
            {"role": "system", "content": "sys"},
            question,
            {"role": "user", "content": "Summary: three pages were searched."},
            {"role": "user", "content": compaction.CONTINUATION_NUDGE},
            {"role": "assistant", "content": "Page 3 says ..."},
        ]
        assert _run_request(history) is question

    def test_compacted_history_without_a_question_pins_nothing(self):
        from agentic.agent.agent import _run_request

        history = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Summary: three pages were searched."},
            {"role": "user", "content": compaction.CONTINUATION_NUDGE},
        ]
        assert _run_request(history) is None

    def test_a_new_question_after_a_compacted_history_is_the_request(self):
        from agentic.agent.agent import _run_request

        new_question = {"role": "user", "content": "and page 4?"}
        history = [
            {"role": "user", "content": "what does page 3 say?"},
            {"role": "user", "content": "Summary: three pages were searched."},
            {"role": "user", "content": compaction.CONTINUATION_NUDGE},
            {"role": "assistant", "content": "Page 3 says ..."},
            new_question,
        ]
        assert _run_request(history) is new_question


# --- Thinking blocks after a removed image -----------------------------------


class TestThinkingBlocksAfterARemovedImage:
    def _history(self):
        from agentic.agent.agent import _build_tool_message

        def step(i):
            tool_msg, image_msg = _build_tool_message(
                f"c{i}",
                [
                    {"type": "text", "text": f"[page {i}]"},
                    {"type": "image_url", "image_url": {"url": _page_image_url(i)}},
                ],
            )
            return [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": f"c{i}",
                            "type": "function",
                            "function": {"name": "knowledge_search", "arguments": "{}"},
                        }
                    ],
                    "thinking_blocks": [
                        {"type": "thinking", "thinking": f"t{i}", "signature": f"s{i}"}
                    ],
                },
                tool_msg,
                image_msg,
            ]

        question = {"role": "user", "content": _QUESTION}
        return question, [
            {"role": "system", "content": "sys"},
            question,
            *step(0),
            *step(1),
            *step(2),
            *step(3),
        ]

    def test_blocks_after_the_first_removed_image_are_dropped(self, monkeypatch):
        from agentic.agent.agent import _within_image_budget

        # Four 300 KB images, room for two: images 0 and 1 are replaced.
        monkeypatch.setenv("AGENT_MAX_INLINE_IMAGE_BYTES", "700000")
        question, history = self._history()
        result = _within_image_budget(history, question)

        assert _image_tags(result) == ["IMG02", "IMG03"]
        # A signature binds everything before its block. The first rewritten
        # message is image message 0 (index 4): the block before it is still
        # valid, every block after it would be rejected on replay.
        assert result[2]["thinking_blocks"] == history[2]["thinking_blocks"]
        for i in (5, 8, 11):
            assert result[i]["role"] == "assistant"
            assert "thinking_blocks" not in result[i]
            assert result[i]["tool_calls"] == history[i]["tool_calls"]
        # The stored history keeps its blocks.
        assert all("thinking_blocks" in history[i] for i in (2, 5, 8, 11))

    def test_blocks_stay_when_no_image_is_removed(self):
        from agentic.agent.agent import _within_image_budget

        question, history = self._history()
        assert _within_image_budget(history, question) is history
