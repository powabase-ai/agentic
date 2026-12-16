"""Tests for the Agent ReAct loop with tool calling."""

import json
import threading
from types import SimpleNamespace
from unittest.mock import patch

import litellm
import pytest

from agentic import Agent
from agentic.agent.tools import BuiltinTool
from agentic.execution.context import ExecutionContext


def _mock_completion_response(content, finish_reason="stop"):
    """Build a mock litellm response."""
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=content,
                    role="assistant",
                    tool_calls=None,
                ),
                finish_reason=finish_reason,
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
        ),
    )


def _mock_tool_call_response(tool_name, arguments, call_id="call_1"):
    """Build a mock litellm response with a tool call."""
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=None,
                    role="assistant",
                    tool_calls=[
                        SimpleNamespace(
                            id=call_id,
                            type="function",
                            function=SimpleNamespace(
                                name=tool_name,
                                arguments=arguments,
                            ),
                        )
                    ],
                ),
                finish_reason="tool_calls",
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
        ),
    )


def _mock_streaming_response(
    content: str = "",
    reasoning: str = "",
    tool_calls: list[dict] | None = None,
    finish_reason: str = "stop",
):
    """Streaming variant of _mock_completion_response.

    Returns an iterator of FakeChunk objects matching what
    ``litellm.completion(stream=True)`` yields.
    """
    from tests.fixtures.streams import (
        content_chunks,
        fake_stream,
        finish_chunk,
        reasoning_chunks,
        role_chunk,
        tool_call_chunks,
        usage_chunk,
    )

    chunks = [role_chunk()]
    if reasoning:
        chunks.extend(reasoning_chunks(reasoning, fragments=3))
    if content:
        chunks.extend(content_chunks(content, fragments=3))
    if tool_calls:
        for i, tc in enumerate(tool_calls):
            chunks.extend(
                tool_call_chunks(
                    name=tc["name"],
                    args=tc.get("args", {}),
                    index=i,
                    frag_count=2,
                )
            )
    chunks.append(finish_chunk(finish_reason))
    chunks.append(usage_chunk(prompt_tokens=10, completion_tokens=5))
    return fake_stream(*chunks)


class TestReactLoopNoTools:
    """Without tools, the loop should run one iteration (backward compat)."""

    @patch("agentic.agent.agent.litellm")
    def test_single_step_no_tools(self, mock_litellm):
        mock_litellm.completion.return_value = _mock_completion_response("Hello!")
        agent = Agent(model="gpt-4o-mini", system_prompt="You are helpful.")
        output = agent.run("Hi")
        assert output.content == "Hello!"
        assert output.status.is_success()
        assert output.steps == 1
        assert output.tool_calls == []
        mock_litellm.completion.assert_called_once()


class TestReactLoopWithTools:
    """LLM calls a tool, gets result, then produces final response."""

    @patch("agentic.agent.agent.litellm")
    def test_tool_call_then_response(self, mock_litellm):
        # Step 1: LLM wants to call a tool
        tool_call_response = _mock_tool_call_response("get_time", "{}")
        # Step 2: LLM produces final response
        final_response = _mock_completion_response("The time is 3pm.")

        mock_litellm.completion.side_effect = [tool_call_response, final_response]

        tool = BuiltinTool(
            name="get_time",
            description="Get current time",
            input_schema={"type": "object", "properties": {}},
            handler=lambda args, ctx: "15:00",
        )

        agent = Agent(model="gpt-4o-mini", system_prompt="You are helpful.")
        output = agent.run("What time is it?", tools={"get_time": tool})

        assert output.content == "The time is 3pm."
        assert output.steps == 2
        assert len(output.tool_calls) == 1
        assert output.tool_calls[0].tool_name == "get_time"
        assert output.tool_calls[0].result == "15:00"
        assert mock_litellm.completion.call_count == 2


class TestReactLoopSafety:
    """Max steps and doom loop detection."""

    @patch("agentic.agent.agent.litellm")
    def test_max_steps_enforced(self, mock_litellm):
        # LLM always wants to call the tool
        tool_call_response = _mock_tool_call_response("noop", "{}")
        final_response = _mock_completion_response("I ran out of steps.")

        # 2 tool-calling steps + 1 final (max_steps=3)
        mock_litellm.completion.side_effect = [
            tool_call_response,
            tool_call_response,
            final_response,
        ]

        tool = BuiltinTool(
            name="noop",
            description="Does nothing",
            input_schema={"type": "object"},
            handler=lambda args, ctx: "ok",
        )

        agent = Agent(model="gpt-4o-mini", system_prompt="You are helpful.")
        output = agent.run("Do stuff", tools={"noop": tool}, max_steps=3)

        assert output.steps == 3
        # On the last step the model may not call a tool: OpenAI takes
        # tool_choice="none", so the tools stay and their use is forbidden.
        last_call_kwargs = mock_litellm.completion.call_args_list[-1]
        assert last_call_kwargs.kwargs["tool_choice"] == "none"

    @patch("agentic.agent.agent.litellm")
    def test_doom_loop_detection(self, mock_litellm):
        # A model that only ever repeats the same call: warned after 3, forced
        # to answer after 6, and still calling the tool on that final step.
        # See tests/test_doom_loop_recovery.py for the recoverable paths.
        def make_tool_call():
            return _mock_tool_call_response("search", '{"q": "same"}')

        mock_litellm.completion.side_effect = [make_tool_call() for _ in range(7)]

        tool = BuiltinTool(
            name="search",
            description="Search",
            input_schema={
                "type": "object",
                "properties": {"q": {"type": "string"}},
            },
            handler=lambda args, ctx: "no results",
        )

        agent = Agent(model="gpt-4o-mini", system_prompt="You are helpful.")
        output = agent.run("Find it", tools={"search": tool}, max_steps=25)

        assert output.status.value == "failed"
        assert "Doom loop detected" in output.error
        assert mock_litellm.completion.call_count == 7


class TestReactLoopEvents:
    """Event emission during the ReAct loop."""

    @patch("agentic.agent.agent.litellm")
    def test_events_emitted(self, mock_litellm):
        tool_call_response = _mock_tool_call_response("ping", "{}")
        final_response = _mock_completion_response("pong")
        mock_litellm.completion.side_effect = [tool_call_response, final_response]

        events = []
        ctx = ExecutionContext(execution_id="test", on_event=lambda e: events.append(e))
        tool = BuiltinTool(
            name="ping",
            description="Ping",
            input_schema={"type": "object"},
            handler=lambda args, ctx: "pong",
        )

        agent = Agent(model="gpt-4o-mini", system_prompt="test")
        output = agent.run("test", context=ctx, tools={"ping": tool})

        event_types = [e["type"] for e in events]
        assert "step_started" in event_types
        assert "tool_call" in event_types
        assert "tool_result" in event_types
        assert "step_completed" in event_types

        # output.events must be populated and match the callback's event list
        assert len(output.events) > 0
        output_event_types = [e["type"] for e in output.events]
        assert "step_started" in output_event_types
        assert "tool_call" in output_event_types
        assert "tool_result" in output_event_types
        assert "step_completed" in output_event_types
        assert output.events == events


class TestAbortIntegration:
    """Abort signal integration with the ReAct loop."""

    @patch("agentic.agent.agent.litellm")
    def test_aborted_before_llm_call(self, mock_litellm):
        """When abort_signal is already set, run() returns cancelled without calling LLM."""
        signal = threading.Event()
        signal.set()  # Already aborted
        ctx = ExecutionContext(execution_id="test", abort_signal=signal)

        agent = Agent(model="gpt-4o-mini", system_prompt="test")
        output = agent.run("test", context=ctx)

        assert output.status.value in ("cancelled", "failed")
        mock_litellm.completion.assert_not_called()


class TestStreamingKillSwitch:
    """Regression guard: AGENT_LLM_STREAMING_ENABLED=false preserves today's behavior."""

    @patch("agentic.agent.agent.litellm")
    def test_streaming_disabled_via_env_preserves_today_behavior(
        self, mock_litellm, monkeypatch
    ):
        """Kill-switch off -> behavior identical to pre-PR. Regression guard.

        With AGENT_LLM_STREAMING_ENABLED=false, agent.run() must:
          - Use the non-streaming litellm.completion path (no stream=True kwarg).
          - Return AgentOutput.content matching the mock response exactly.
          - Emit zero content_delta / reasoning_delta events via on_event.
        """
        # Conftest already pins to "false"; explicit here for clarity / belt-and-braces.
        monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "false")

        mock_litellm.completion.return_value = _mock_completion_response("hi")

        events = []
        ctx = ExecutionContext(execution_id="test", on_event=lambda e: events.append(e))

        agent = Agent(model="gpt-4o-mini", system_prompt="test")
        output = agent.run("Hello", context=ctx)

        # AgentOutput shape matches today's non-streaming behavior.
        assert output.content == "hi"
        assert output.status.is_success()
        assert output.steps == 1
        assert output.tool_calls == []

        # litellm was called in non-streaming mode.
        mock_litellm.completion.assert_called_once()
        call_kwargs = mock_litellm.completion.call_args.kwargs
        assert not call_kwargs.get("stream"), (
            "kill-switch off must not pass stream=True"
        )

        # No streaming-specific events were emitted.
        emitted_types = [e["type"] for e in events]
        assert "content_delta" not in emitted_types
        assert "reasoning_delta" not in emitted_types
        assert output.events == events


class TestStreamingContentDeltaEmission:
    """Streaming on -> content_delta events fire; line ~563 reasoning emit is suppressed.

    When streaming is enabled, the LLM's intermediary
    prose alongside tool calls is already streamed via content_delta to the chat
    bubble — re-emitting it as a terminal reasoning event would duplicate.
    """

    @patch("agentic.agent.agent.litellm")
    def test_streaming_emits_content_delta_events(self, mock_litellm, monkeypatch):
        """Streaming on -> content_delta events fire for each fragment, no
        duplicate reasoning event from line ~563."""
        monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "true")

        # Step 1: streaming response with content + tool call (triggers
        # has_tool_calls=True AND assistant_msg.content non-empty path).
        # Step 2: streaming response with content only (loop terminates).
        step1 = _mock_streaming_response(
            content="thinking out loud",
            tool_calls=[{"name": "search_kb", "args": {"q": "x"}}],
            finish_reason="tool_calls",
        )
        step2 = _mock_streaming_response(content="done", finish_reason="stop")
        mock_litellm.completion.side_effect = [step1, step2]

        tool = BuiltinTool(
            name="search_kb",
            description="Search the KB",
            input_schema={
                "type": "object",
                "properties": {"q": {"type": "string"}},
            },
            handler=lambda args, ctx: "result",
        )

        events = []
        ctx = ExecutionContext(execution_id="test", on_event=lambda e: events.append(e))

        agent = Agent(model="gpt-4o-mini", system_prompt="test")
        output = agent.run("What's in the KB?", context=ctx, tools={"search_kb": tool})

        assert output.status.is_success()

        # 1. content_delta events fire for each fragment.
        content_deltas = [e for e in events if e.get("type") == "content_delta"]
        assert len(content_deltas) > 0, "expected at least one content_delta event"

        # 2. Concatenated content_delta deltas equal the prose from step 1.
        # (step 2's "done" deltas also flow, so check that step 1's prose is a
        # contiguous substring of the concatenation, OR sum to the full string.)
        joined = "".join(e["delta"] for e in content_deltas)
        assert "thinking out loud" in joined, (
            f"expected step-1 prose in joined deltas, got: {joined!r}"
        )

        # 3. No reasoning event WITHOUT a "source" field (line ~563 must not fire
        # when streaming is on). The reasoning emit at line ~552 (with
        # source="thinking") would not fire either since the mock has no
        # reasoning_content.
        bare_reasoning_events = [
            e for e in events if e.get("type") == "reasoning" and "source" not in e
        ]
        assert bare_reasoning_events == [], (
            f"line ~563 reasoning emit must be gated off when streaming is on; "
            f"got: {bare_reasoning_events}"
        )

    @patch("agentic.agent.agent.litellm")
    def test_line_506_emits_when_streaming_disabled(self, mock_litellm, monkeypatch):
        """Kill switch off -> line ~563 still fires for has_tool_calls + content
        steps. Regression guard for today's behavior."""
        monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "false")

        # Non-streaming response with BOTH content and a tool call.
        step1 = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="let me search for that",
                        role="assistant",
                        tool_calls=[
                            SimpleNamespace(
                                id="call_1",
                                type="function",
                                function=SimpleNamespace(
                                    name="search_kb",
                                    arguments='{"q": "x"}',
                                ),
                            )
                        ],
                    ),
                    finish_reason="tool_calls",
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=10, completion_tokens=5, total_tokens=15
            ),
        )
        step2 = _mock_completion_response("done")
        mock_litellm.completion.side_effect = [step1, step2]

        tool = BuiltinTool(
            name="search_kb",
            description="Search the KB",
            input_schema={
                "type": "object",
                "properties": {"q": {"type": "string"}},
            },
            handler=lambda args, ctx: "result",
        )

        events = []
        ctx = ExecutionContext(execution_id="test", on_event=lambda e: events.append(e))

        agent = Agent(model="gpt-4o-mini", system_prompt="test")
        output = agent.run("What's in the KB?", context=ctx, tools={"search_kb": tool})

        assert output.status.is_success()

        # Line ~563 must fire: a reasoning event with NO source field, content =
        # the assistant's prose alongside the tool call.
        bare_reasoning_events = [
            e for e in events if e.get("type") == "reasoning" and "source" not in e
        ]
        assert len(bare_reasoning_events) == 1, (
            f"expected exactly one bare reasoning event, got: {bare_reasoning_events}"
        )
        assert bare_reasoning_events[0]["content"] == "let me search for that"


class TestMidStreamErrorSyntheticEvents:
    """T10/M5: when accumulate_stream raises StreamPartialError mid-iteration,
    agent.py emits synthetic terminal events (chunk + reasoning + error) so
    the FE retains partial context and the route layer can persist them."""

    @patch("agentic.agent.agent.litellm")
    def test_mid_stream_error_emits_chunk_and_reasoning_then_error(
        self, mock_litellm, monkeypatch
    ):
        """M5/M2: stream raises mid-iteration with both partial content and
        partial reasoning -> synthetic terminal events emitted in order:
        chunk, reasoning (source=thinking), error."""
        monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "true")

        from tests.fixtures.streams import (
            content_chunks,
            reasoning_chunks,
            role_chunk,
        )

        def failing_stream():
            yield role_chunk()
            yield from reasoning_chunks("thinking hard", fragments=2)
            yield from content_chunks("partial answer", fragments=2)
            raise ConnectionError("upstream connection dropped")

        mock_litellm.completion.return_value = failing_stream()

        events = []
        ctx = ExecutionContext(execution_id="test", on_event=lambda e: events.append(e))
        agent = Agent(model="gpt-4o-mini", system_prompt="test")
        output = agent.run("Hello", context=ctx)

        # Outer except catches the re-raised StreamPartialError -> FAILED
        assert output.status.value == "failed"

        # Live deltas fired before the error
        content_deltas = [e for e in events if e.get("type") == "content_delta"]
        reasoning_deltas = [e for e in events if e.get("type") == "reasoning_delta"]
        assert len(content_deltas) > 0, "expected content_delta events before error"
        assert len(reasoning_deltas) > 0, "expected reasoning_delta events before error"

        # Find the synthetic terminal events fired AFTER the deltas
        # (they live alongside step_started/etc., so filter by type and
        # check ordering by index in the events list).
        synth_chunk = [e for e in events if e.get("type") == "chunk"]
        synth_reasoning = [
            e
            for e in events
            if e.get("type") == "reasoning" and e.get("source") == "thinking"
        ]
        error_events = [e for e in events if e.get("type") == "error"]

        assert len(synth_chunk) == 1, (
            f"expected exactly 1 synthetic chunk event, got: {synth_chunk}"
        )
        assert len(synth_reasoning) == 1, (
            f"expected exactly 1 synthetic reasoning event, got: {synth_reasoning}"
        )
        assert len(error_events) == 1, (
            f"expected exactly 1 error event, got: {error_events}"
        )

        # Synthetic chunk content == joined content fragments
        assert synth_chunk[0]["content"] == "partial answer"
        # Synthetic reasoning content == joined reasoning fragments, source=thinking
        assert synth_reasoning[0]["content"] == "thinking hard"
        assert synth_reasoning[0]["source"] == "thinking"

        # Order: chunk -> reasoning -> error
        chunk_idx = events.index(synth_chunk[0])
        reasoning_idx = events.index(synth_reasoning[0])
        error_idx = events.index(error_events[0])
        assert chunk_idx < reasoning_idx < error_idx, (
            f"expected chunk -> reasoning -> error order, got indices "
            f"chunk={chunk_idx}, reasoning={reasoning_idx}, error={error_idx}"
        )

    @patch("agentic.agent.agent.litellm")
    def test_mid_stream_error_only_content(self, mock_litellm, monkeypatch):
        """Variant: stream errors after content but before reasoning ever fires.
        Expect synthetic chunk + error, NO synthetic reasoning."""
        monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "true")

        from tests.fixtures.streams import content_chunks, role_chunk

        def failing_stream():
            yield role_chunk()
            yield from content_chunks("hello world", fragments=2)
            raise ConnectionError("upstream closed")

        mock_litellm.completion.return_value = failing_stream()

        events = []
        ctx = ExecutionContext(execution_id="test", on_event=lambda e: events.append(e))
        agent = Agent(model="gpt-4o-mini", system_prompt="test")
        output = agent.run("Hi", context=ctx)

        assert output.status.value == "failed"

        synth_chunk = [e for e in events if e.get("type") == "chunk"]
        synth_reasoning = [
            e
            for e in events
            if e.get("type") == "reasoning" and e.get("source") == "thinking"
        ]
        error_events = [e for e in events if e.get("type") == "error"]

        assert len(synth_chunk) == 1, f"expected synthetic chunk, got: {synth_chunk}"
        assert synth_chunk[0]["content"] == "hello world"
        assert synth_reasoning == [], (
            f"expected NO synthetic reasoning, got: {synth_reasoning}"
        )
        assert len(error_events) == 1

    @patch("agentic.agent.agent.litellm")
    def test_mid_stream_error_only_reasoning(self, mock_litellm, monkeypatch):
        """Variant: stream errors after reasoning but before any content fragment.
        Expect synthetic reasoning + error, NO synthetic chunk (m3 v3 edge case)."""
        monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "true")

        from tests.fixtures.streams import reasoning_chunks, role_chunk

        def failing_stream():
            yield role_chunk()
            yield from reasoning_chunks("just thinking", fragments=2)
            raise ConnectionError("upstream closed")

        mock_litellm.completion.return_value = failing_stream()

        events = []
        ctx = ExecutionContext(execution_id="test", on_event=lambda e: events.append(e))
        agent = Agent(model="gpt-4o-mini", system_prompt="test")
        output = agent.run("Hi", context=ctx)

        assert output.status.value == "failed"

        synth_chunk = [e for e in events if e.get("type") == "chunk"]
        synth_reasoning = [
            e
            for e in events
            if e.get("type") == "reasoning" and e.get("source") == "thinking"
        ]
        error_events = [e for e in events if e.get("type") == "error"]

        assert synth_chunk == [], f"expected NO synthetic chunk, got: {synth_chunk}"
        assert len(synth_reasoning) == 1, (
            f"expected synthetic reasoning, got: {synth_reasoning}"
        )
        assert synth_reasoning[0]["content"] == "just thinking"
        assert synth_reasoning[0]["source"] == "thinking"
        assert len(error_events) == 1


def _with_cache_usage(response, cached: int, written: int):
    """Attach prompt-cache usage in the shape litellm reports it."""
    response.usage = SimpleNamespace(
        prompt_tokens=100,
        completion_tokens=5,
        total_tokens=105,
        prompt_tokens_details=SimpleNamespace(
            cached_tokens=cached, cache_creation_tokens=written
        ),
    )
    return response


def _markers(kwargs: dict) -> int:
    """Number of prompt-cache breakpoints one LLM call carries."""
    return json.dumps(kwargs["messages"], default=str).count(
        '"cache_control"'
    ) + json.dumps(kwargs.get("tools") or []).count('"cache_control"')


class TestPromptCacheBreakpoints:
    """Anthropic-family models need explicit cache breakpoints on every call;
    other providers cache automatically and must get none. The breakpoints
    live on the outgoing request only — never in the stored history, where
    they would pile up past the provider's limit of 4."""

    _EPHEMERAL = {"type": "ephemeral"}

    @staticmethod
    def _lookup_tool():
        return BuiltinTool(
            name="lookup",
            description="Look something up",
            input_schema={"type": "object", "properties": {"q": {"type": "string"}}},
            handler=lambda args, ctx: "found",
        )

    def _run_three_steps(self, mock_litellm, model):
        mock_litellm.completion.side_effect = [
            _mock_tool_call_response("lookup", '{"q": "a"}', call_id="call_1"),
            _mock_tool_call_response("lookup", '{"q": "b"}', call_id="call_2"),
            _mock_completion_response("done"),
        ]
        agent = Agent(model=model, system_prompt="You are a bot.")
        output = agent.run("question", tools={"lookup": self._lookup_tool()})
        calls = [c.kwargs for c in mock_litellm.completion.call_args_list]
        return output, calls

    @patch("agentic.agent.agent.litellm")
    def test_claude_marks_tools_system_and_last_message_on_every_call(
        self, mock_litellm, monkeypatch
    ):
        monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "false")
        output, calls = self._run_three_steps(mock_litellm, "claude-opus-4-8")

        assert output.status.is_success()
        assert len(calls) == 3
        for kwargs in calls:
            assert kwargs["tools"][-1]["cache_control"] == self._EPHEMERAL
            assert kwargs["messages"][0]["role"] == "system"
            assert kwargs["messages"][0]["cache_control"] == self._EPHEMERAL
            assert kwargs["messages"][-1]["cache_control"] == self._EPHEMERAL
            # Exactly 3 — the previous step's history breakpoint must not
            # linger once the conversation has grown past it.
            assert _markers(kwargs) == 3
        # From step 2 on, the history breakpoint sits on the newest tool result.
        assert calls[1]["messages"][-1]["role"] == "tool"
        assert calls[2]["messages"][-1]["role"] == "tool"

    @patch("agentic.agent.agent.litellm")
    def test_history_never_carries_breakpoints(self, mock_litellm, monkeypatch):
        monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "false")
        output, _ = self._run_three_steps(mock_litellm, "claude-opus-4-8")
        assert output.messages
        assert "cache_control" not in json.dumps(output.messages, default=str)

    @patch("agentic.agent.agent.litellm")
    def test_non_claude_model_gets_no_breakpoints(self, mock_litellm, monkeypatch):
        monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "false")
        _, calls = self._run_three_steps(mock_litellm, "gpt-5.4")
        assert len(calls) == 3
        assert [_markers(kwargs) for kwargs in calls] == [0, 0, 0]

    @patch("agentic.agent.agent.litellm")
    def test_claude_last_step_keeps_tools_with_tool_choice_none(
        self, mock_litellm, monkeypatch
    ):
        # A Claude thinking block's signature binds the tool set of every later
        # request, so the last step cannot drop the tools without invalidating
        # the blocks it replays. It keeps them, forbids their use with
        # tool_choice="none", and — its prefix now matching the earlier
        # steps' — carries breakpoints to read the cached prefix.
        monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "false")
        mock_litellm.get_llm_provider.side_effect = litellm.get_llm_provider
        mock_litellm.completion.return_value = _mock_completion_response("done")
        agent = Agent(model="claude-opus-4-8", system_prompt="You are a bot.")
        agent.run("question", tools={"lookup": self._lookup_tool()}, max_steps=1)

        kwargs = mock_litellm.completion.call_args.kwargs
        assert [t["function"]["name"] for t in kwargs["tools"]] == ["lookup"]
        assert kwargs["tool_choice"] == "none"
        assert kwargs["tools"][-1]["cache_control"] == self._EPHEMERAL
        assert _markers(kwargs) == 3

    @pytest.mark.parametrize(
        "model",
        [
            "gpt-5.4",
            "azure/my-deployment",
            "openrouter/moonshotai/kimi-k3",
            "gemini/gemini-2.5-pro",
            "vertex_ai/gemini-2.5-pro",
            "mistral/mistral-large-latest",
            "berget/zai-org/GLM-5.3-Flash",
            "lyceum/moonshotai/kimi-k3.1-pro",
        ],
    )
    @patch("agentic.agent.agent.litellm")
    def test_last_step_keeps_tools_with_tool_choice_none_where_accepted(
        self, mock_litellm, monkeypatch, model
    ):
        # Withholding the tools on the last step got an empty answer from
        # Lyceum and the model's tool-call syntax as text from OpenRouter.
        # Every provider that takes tool_choice="none" keeps the tools and
        # forbids their use, as the Anthropic route always did.
        monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "false")
        monkeypatch.setenv("BERGET_API_KEY", "test-key")
        monkeypatch.setenv("LYCEUM_API_KEY", "test-key")
        mock_litellm.get_llm_provider.side_effect = litellm.get_llm_provider
        mock_litellm.completion.return_value = _mock_completion_response("done")
        agent = Agent(model=model, system_prompt="You are a bot.")
        agent.run("question", tools={"lookup": self._lookup_tool()}, max_steps=1)

        kwargs = mock_litellm.completion.call_args.kwargs
        assert [t["function"]["name"] for t in kwargs["tools"]] == ["lookup"]
        assert kwargs["tool_choice"] == "none"
        assert _markers(kwargs) == 0

    @pytest.mark.parametrize(
        "model",
        [
            "bedrock/anthropic.claude-3-5-sonnet-20240620-v1:0",
            "ollama/llama3",
            "vertex_ai/claude-sonnet-4-5",
            "deepseek/deepseek-chat",
        ],
    )
    @patch("agentic.agent.agent.litellm")
    def test_last_step_still_withholds_tools_elsewhere(
        self, mock_litellm, monkeypatch, model
    ):
        # Bedrock: litellm refuses tool_choice="none"; Ollama: litellm drops
        # the tools for it; the rest are unchecked. Today's behaviour stays.
        monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "false")
        mock_litellm.get_llm_provider.side_effect = litellm.get_llm_provider
        mock_litellm.completion.return_value = _mock_completion_response("done")
        agent = Agent(model=model, system_prompt="You are a bot.")
        agent.run("question", tools={"lookup": self._lookup_tool()}, max_steps=1)

        kwargs = mock_litellm.completion.call_args.kwargs
        assert "tools" not in kwargs
        assert "tool_choice" not in kwargs

    @patch("agentic.agent.agent.litellm")
    def test_last_step_with_response_format_withholds_tools_on_every_route(
        self, mock_litellm, monkeypatch
    ):
        monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "false")
        mock_litellm.get_llm_provider.side_effect = litellm.get_llm_provider
        mock_litellm.completion.return_value = _mock_completion_response("done")
        agent = Agent(model="gpt-5.4", system_prompt="You are a bot.")
        agent.run(
            "question",
            tools={"lookup": self._lookup_tool()},
            max_steps=1,
            response_format={"type": "json_object"},
        )

        kwargs = mock_litellm.completion.call_args.kwargs
        assert "tools" not in kwargs
        assert "tool_choice" not in kwargs

    @patch("agentic.agent.agent.litellm")
    def test_steps_before_the_last_send_no_tool_choice(self, mock_litellm, monkeypatch):
        monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "false")
        _, calls = self._run_three_steps(mock_litellm, "gpt-5.4")
        assert all("tool_choice" not in kwargs for kwargs in calls)

    @patch("agentic.agent.agent.litellm")
    def test_claude_last_step_with_response_format_withholds_tools(
        self, mock_litellm, monkeypatch
    ):
        # LiteLLM implements `response_format` on Claude as a forced
        # json_tool_call. Keeping tools + tool_choice="none" for the last-step
        # rule would override that forcing, so response_format wins: fall back
        # to today's behavior on that step (tools withheld, no tool_choice).
        monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "false")
        mock_litellm.get_llm_provider.side_effect = litellm.get_llm_provider
        mock_litellm.completion.return_value = _mock_completion_response("done")
        agent = Agent(model="anthropic/claude-opus-4-8", system_prompt="You are a bot.")
        agent.run(
            "question",
            tools={"lookup": self._lookup_tool()},
            max_steps=1,
            response_format={"type": "json_object"},
        )

        kwargs = mock_litellm.completion.call_args.kwargs
        assert "tools" not in kwargs
        assert "tool_choice" not in kwargs

    @patch("agentic.agent.agent.litellm")
    def test_agent_without_tools_marks_system_and_history(
        self, mock_litellm, monkeypatch
    ):
        monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "false")
        mock_litellm.completion.return_value = _mock_completion_response("done")
        agent = Agent(model="claude-opus-4-8", system_prompt="You are a bot.")
        agent.run("question")

        kwargs = mock_litellm.completion.call_args.kwargs
        assert kwargs["messages"][0]["cache_control"] == self._EPHEMERAL
        assert kwargs["messages"][-1]["cache_control"] == self._EPHEMERAL
        assert _markers(kwargs) == 2

    @patch("agentic.agent.agent.litellm")
    def test_caller_breakpoints_never_push_a_request_past_four(
        self, mock_litellm, monkeypatch
    ):
        # A caller managing its own caching can pass block-level breakpoints in
        # the input; they survive normalization and count toward the limit.
        monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "false")
        mock_litellm.completion.side_effect = [
            _mock_tool_call_response("lookup", '{"q": "a"}', call_id="call_1"),
            _mock_completion_response("done"),
        ]
        caller_input = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "doc one",
                        "cache_control": self._EPHEMERAL,
                    }
                ],
            },
            {"role": "assistant", "content": "noted"},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "doc two",
                        "cache_control": self._EPHEMERAL,
                    }
                ],
            },
        ]
        agent = Agent(model="claude-opus-4-8", system_prompt="You are a bot.")
        agent.run(caller_input, tools={"lookup": self._lookup_tool()})

        calls = [c.kwargs for c in mock_litellm.completion.call_args_list]
        assert len(calls) == 2
        assert [_markers(kwargs) for kwargs in calls] == [4, 4]

    @patch("agentic.agent.agent.litellm")
    def test_streaming_calls_carry_breakpoints(self, mock_litellm, monkeypatch):
        monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "true")
        mock_litellm.completion.side_effect = [
            _mock_streaming_response(
                tool_calls=[{"name": "lookup", "args": {"q": "a"}}],
                finish_reason="tool_calls",
            ),
            _mock_streaming_response(content="done"),
        ]
        agent = Agent(model="claude-opus-4-8", system_prompt="You are a bot.")
        output = agent.run("question", tools={"lookup": self._lookup_tool()})

        assert output.status.is_success()
        calls = [c.kwargs for c in mock_litellm.completion.call_args_list]
        assert len(calls) == 2
        assert all(kwargs["stream"] is True for kwargs in calls)
        assert [_markers(kwargs) for kwargs in calls] == [3, 3]

    @patch("agentic.agent.agent.litellm")
    def test_cache_read_and_write_tokens_are_summed_across_steps(
        self, mock_litellm, monkeypatch
    ):
        monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "false")
        mock_litellm.completion.side_effect = [
            _with_cache_usage(
                _mock_tool_call_response("lookup", '{"q": "a"}', call_id="call_1"),
                cached=0,
                written=50,
            ),
            _with_cache_usage(
                _mock_tool_call_response("lookup", '{"q": "b"}', call_id="call_2"),
                cached=50,
                written=20,
            ),
            _with_cache_usage(_mock_completion_response("done"), cached=70, written=10),
        ]
        agent = Agent(model="claude-opus-4-8", system_prompt="You are a bot.")
        output = agent.run("question", tools={"lookup": self._lookup_tool()})

        assert output.usage["cached_tokens"] == 120
        assert output.usage["cache_creation_tokens"] == 80


def _lookup_tool() -> BuiltinTool:
    return BuiltinTool(
        name="lookup",
        description="Look something up",
        input_schema={"type": "object", "properties": {"q": {"type": "string"}}},
        handler=lambda args, ctx: "found",
    )


class TestParallelToolCalls:
    """``Agent(parallel_tool_calls=...)`` goes to the provider on every step
    that offers tools the model may call; unset, nothing is sent."""

    def _calls(self, mock_litellm, monkeypatch, model="gpt-5.4", **agent_kwargs):
        monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "false")
        mock_litellm.get_llm_provider.side_effect = litellm.get_llm_provider
        mock_litellm.completion.side_effect = [
            _mock_tool_call_response("lookup", '{"q": "a"}', call_id="call_1"),
            _mock_tool_call_response("lookup", '{"q": "b"}', call_id="call_2"),
            _mock_completion_response("done"),
        ]
        agent = Agent(model=model, system_prompt="You are a bot.", **agent_kwargs)
        output = agent.run("question", tools={"lookup": _lookup_tool()}, max_steps=3)
        assert output.status.is_success(), output.error
        return [c.kwargs for c in mock_litellm.completion.call_args_list]

    @patch("agentic.agent.agent.litellm")
    def test_unset_sends_nothing(self, mock_litellm, monkeypatch):
        calls = self._calls(mock_litellm, monkeypatch)
        assert all("parallel_tool_calls" not in kwargs for kwargs in calls)

    @pytest.mark.parametrize("value", [False, True])
    @patch("agentic.agent.agent.litellm")
    def test_set_is_sent_while_tools_may_be_called(
        self, mock_litellm, monkeypatch, value
    ):
        calls = self._calls(mock_litellm, monkeypatch, parallel_tool_calls=value)
        assert [kwargs.get("parallel_tool_calls") for kwargs in calls[:2]] == [
            value,
            value,
        ]
        # The last step forbids tool use (tool_choice="none"): no parallelism
        # to set, and on Anthropic litellm would fold it into that tool_choice.
        assert calls[2]["tool_choice"] == "none"
        assert "parallel_tool_calls" not in calls[2]

    @pytest.mark.parametrize(
        "model",
        [
            # OpenAI's own o-series ids now run as gpt-5.4 models (see
            # test_retired_models); Azure still serves the o-series.
            "azure/o3",
            "azure/o3-mini",
            "azure/o4-mini",
            "azure/o3-pro",
            "ollama_chat/llama3",
            "cohere_chat/command-r",
        ],
    )
    @patch("agentic.agent.agent.litellm")
    def test_not_sent_to_a_model_litellm_would_refuse_it_for(
        self, mock_litellm, monkeypatch, caplog, model
    ):
        """litellm raises UnsupportedParamsError for these before sending
        anything; the run goes on without the setting and says so once."""
        with caplog.at_level("WARNING", logger="agentic.agent.agent"):
            calls = self._calls(
                mock_litellm, monkeypatch, model=model, parallel_tool_calls=False
            )
        assert all("parallel_tool_calls" not in kwargs for kwargs in calls)
        records = [
            r
            for r in caplog.records
            if r.getMessage() == "parallel_tool_calls_not_sent"
        ]
        assert len(records) == 1
        assert records[0].reason == "unsupported_by_model"
        assert records[0].model == model

    @patch("agentic.agent.agent.litellm")
    def test_not_sent_on_the_responses_route_of_an_o_series_model(
        self, mock_litellm, monkeypatch
    ):
        calls = self._calls(
            mock_litellm,
            monkeypatch,
            model="azure/o3",
            reasoning_effort="high",
            parallel_tool_calls=False,
        )
        assert calls[0]["model"] == "azure/responses/o3"
        assert all("parallel_tool_calls" not in kwargs for kwargs in calls)

    @patch("agentic.agent.agent.litellm")
    def test_sent_on_the_responses_route_of_a_model_that_takes_it(
        self, mock_litellm, monkeypatch
    ):
        calls = self._calls(
            mock_litellm,
            monkeypatch,
            model="gpt-5-mini",
            reasoning_effort="high",
            parallel_tool_calls=False,
        )
        assert calls[0]["model"] == "openai/responses/gpt-5-mini"
        assert [kwargs.get("parallel_tool_calls") for kwargs in calls[:2]] == [
            False,
            False,
        ]

    @pytest.mark.parametrize(
        "model", ["anthropic/claude-3-5-sonnet-20241022", "gpt-5.4"]
    )
    @patch("agentic.agent.agent.litellm")
    def test_not_sent_with_response_format(
        self, mock_litellm, monkeypatch, caplog, model
    ):
        """On some Claude models litellm forces response_format through a
        json_tool_call tool_choice, which the setting would replace."""
        monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "false")
        mock_litellm.get_llm_provider.side_effect = litellm.get_llm_provider
        mock_litellm.completion.side_effect = [
            _mock_tool_call_response("lookup", '{"q": "a"}'),
            _mock_completion_response('{"answer": "x"}'),
        ]
        with caplog.at_level("WARNING", logger="agentic.agent.agent"):
            Agent(model=model, parallel_tool_calls=False).run(
                "question",
                tools={"lookup": _lookup_tool()},
                max_steps=3,
                response_format={"type": "json_object"},
            )
        calls = [c.kwargs for c in mock_litellm.completion.call_args_list]
        assert len(calls) == 2
        assert all("parallel_tool_calls" not in kwargs for kwargs in calls)
        assert all(kwargs["response_format"] for kwargs in calls)
        records = [
            r
            for r in caplog.records
            if r.getMessage() == "parallel_tool_calls_not_sent"
        ]
        assert [r.reason for r in records] == ["response_format"]

    @patch("agentic.agent.agent.litellm")
    def test_not_sent_without_tools(self, mock_litellm, monkeypatch):
        monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "false")
        mock_litellm.completion.return_value = _mock_completion_response("done")
        Agent(model="gpt-5.4", parallel_tool_calls=False).run("question")
        assert "parallel_tool_calls" not in mock_litellm.completion.call_args.kwargs

    @patch("agentic.agent.agent.litellm")
    def test_not_sent_on_a_last_step_that_withholds_tools(
        self, mock_litellm, monkeypatch
    ):
        monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "false")
        mock_litellm.get_llm_provider.side_effect = litellm.get_llm_provider
        mock_litellm.completion.return_value = _mock_completion_response("done")
        Agent(model="ollama/llama3", parallel_tool_calls=False).run(
            "question", tools={"lookup": _lookup_tool()}, max_steps=1
        )
        kwargs = mock_litellm.completion.call_args.kwargs
        assert "tools" not in kwargs
        assert "parallel_tool_calls" not in kwargs

    @pytest.mark.parametrize("value", ["false", 0, 1])
    def test_only_a_bool_or_none_is_accepted(self, value):
        with pytest.raises(TypeError, match="parallel_tool_calls"):
            Agent(model="gpt-5.4", parallel_tool_calls=value)


class TestChatTemplateTokensInTheFinalAnswer:
    """The final-answer rule (``agentic.llm.clean_final_answer``) on every
    provider: trailing end-of-turn tokens are stripped and the answer kept;
    an answer with tool-call markup is withheld as an empty answer is (the
    run completes without content) and logged without its text; any other
    text ships. A streamed answer agrees with the returned one."""

    _LEAKED = (
        "<|tool_calls_section_begin|><|tool_call_begin|>functions.lookup:0"
        '<|tool_call_argument_begin|>{"q": "secret-ish text"}<|tool_call_end|>'
    )

    def _run(
        self, mock_litellm, monkeypatch, answer, caplog, model="gpt-5.4", **run_kwargs
    ):
        monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "false")
        mock_litellm.get_llm_provider.side_effect = litellm.get_llm_provider
        mock_litellm.completion.return_value = _mock_completion_response(answer)
        events: list[dict] = []
        with caplog.at_level("WARNING", logger="agentic.agent.agent"):
            output = Agent(model=model).run(
                "question",
                context=ExecutionContext(on_event=events.append),
                **run_kwargs,
            )
        return output, events

    @patch("agentic.agent.agent.litellm")
    def test_withheld_on_the_last_step(self, mock_litellm, monkeypatch, caplog):
        output, events = self._run(
            mock_litellm,
            monkeypatch,
            self._LEAKED,
            caplog,
            tools={"lookup": _lookup_tool()},
            max_steps=1,
        )
        assert output.status.is_success()
        assert output.content is None
        assert output.messages[-1] == {"role": "assistant", "content": None}
        withheld = [e for e in events if e["type"] == "final_answer_withheld"]
        assert len(withheld) == 1
        assert withheld[0]["step"] == 1
        assert withheld[0]["reason"] == "tool_call_markup"
        assert "<|" not in json.dumps(withheld)
        records = [
            r for r in caplog.records if r.getMessage() == "final_answer_withheld"
        ]
        assert len(records) == 1
        assert records[0].reason == "tool_call_markup"
        assert records[0].content_chars == len(self._LEAKED)
        assert "secret-ish" not in caplog.text
        assert "<|" not in caplog.text

    @pytest.mark.parametrize(
        "answer",
        [
            'Checking.\n<|open|>lookup<|sep|>{"q": "x"}<|close|>',
            'Checking.<|open|>lookup<|sep|>{"q": "x"}<|close|>',
            "Looking. <|tool_calls_section_begin|><|tool_call_begin|>functions.x:0",
            '<|python_tag|>{"name": "lookup", "parameters": {}}',
            "<tool_call>lookup\n<arg_key>q</arg_key><arg_value>x</arg_value>",
            '[TOOL_CALLS][{"name": "lookup", "arguments": {}}]',
            '<|tool-call|>{"name": "lookup"}',
        ],
    )
    @pytest.mark.parametrize("model", ["gpt-5.4", "openai/gpt-4o"])
    @patch("agentic.agent.agent.litellm")
    def test_tool_call_markup_is_withheld_on_any_step(
        self, mock_litellm, monkeypatch, caplog, answer, model
    ):
        output, events = self._run(mock_litellm, monkeypatch, answer, caplog, model)
        assert output.status.is_success()
        assert output.content is None
        assert [e["type"] for e in events].count("final_answer_withheld") == 1

    @pytest.mark.parametrize(
        ("answer", "kept"),
        [
            ("Done.<|im_end|>", "Done."),
            ("Done.<|eot_id|>\n", "Done."),
            ("Done.<|end|><|endoftext|>", "Done."),
            ("<|end|>", ""),
        ],
    )
    @patch("agentic.agent.agent.litellm")
    def test_trailing_end_of_turn_tokens_are_stripped(
        self, mock_litellm, monkeypatch, caplog, answer, kept
    ):
        output, events = self._run(mock_litellm, monkeypatch, answer, caplog)
        assert output.status.is_success()
        assert output.content == kept
        # The stored history holds what was returned.
        assert output.messages[-1] == {"role": "assistant", "content": kept}
        assert not [e for e in events if e["type"] == "final_answer_withheld"]

    @pytest.mark.parametrize(
        "answer",
        [
            "Plain answer [1].",
            "GPT-2 marks the end of a document with the token `<|endoftext|>`.",
            "In ChatML, `<|im_end|>` closes a turn.",
            "a <| b |> c",  # spaces: not a template token
            "x || y, a < b, c > d",
            "",
        ],
    )
    @patch("agentic.agent.agent.litellm")
    def test_an_ordinary_answer_is_returned(
        self, mock_litellm, monkeypatch, caplog, answer
    ):
        output, events = self._run(
            mock_litellm, monkeypatch, answer, caplog, model="openai/gpt-4o"
        )
        assert output.content == answer
        assert not [e for e in events if e["type"] == "final_answer_withheld"]

    def _streamed(self, mock_litellm, monkeypatch, steps):
        monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "true")
        mock_litellm.get_llm_provider.side_effect = litellm.get_llm_provider
        mock_litellm.completion.side_effect = steps
        events: list[dict] = []
        output = Agent(model="openai/gpt-4o").run(
            "question",
            context=ExecutionContext(on_event=events.append),
            tools={"lookup": _lookup_tool()},
        )
        deltas = "".join(e["delta"] for e in events if e["type"] == "content_delta")
        return output, events, deltas

    @pytest.mark.parametrize(
        ("answer", "kept"),
        [
            ("The answer is four.<|im_end|>", "The answer is four."),
            (
                "GPT-2 ends a document with `<|endoftext|>`.",
                "GPT-2 ends a document with `<|endoftext|>`.",
            ),
        ],
    )
    @patch("agentic.agent.agent.litellm")
    def test_a_streamed_answer_shows_what_is_returned(
        self, mock_litellm, monkeypatch, answer, kept
    ):
        output, events, deltas = self._streamed(
            mock_litellm, monkeypatch, [_mock_streaming_response(content=answer)]
        )
        assert output.status.is_success(), output.error
        assert output.content == kept
        assert output.messages[-1]["content"] == kept
        assert deltas == kept

    @patch("agentic.agent.agent.litellm")
    def test_a_streamed_answer_with_markup_never_shows_the_markup(
        self, mock_litellm, monkeypatch
    ):
        output, events, deltas = self._streamed(
            mock_litellm,
            monkeypatch,
            [
                _mock_streaming_response(
                    content="Looking. ",
                    tool_calls=[{"name": "lookup", "args": {"q": "x"}}],
                    finish_reason="tool_calls",
                ),
                _mock_streaming_response(content="Let me search.\n" + self._LEAKED),
            ],
        )
        assert output.status.is_success(), output.error
        assert output.content is None
        assert output.messages[-1]["content"] is None
        assert "<|" not in deltas
        assert "secret-ish" not in deltas
        # Text before the markup may have been shown (here the markup came in
        # the delta that held it, so it was not); a host withdraws what was
        # shown on this event.
        assert deltas == "Looking. "
        assert [e["type"] for e in events].count("final_answer_withheld") == 1

    @pytest.mark.parametrize(
        "answer",
        ["Use a <", "Ends with <|im_e", "Intro.\n<tool_call>search"],
    )
    @patch("agentic.agent.agent.litellm")
    def test_a_streamed_answer_whose_tail_is_held_shows_all_of_it(
        self, mock_litellm, monkeypatch, answer
    ):
        """The filter holds the tail until the stream ends; the loop's
        finish() releases it."""
        output, events, deltas = self._streamed(
            mock_litellm, monkeypatch, [_mock_streaming_response(content=answer)]
        )
        assert output.status.is_success(), output.error
        assert output.content == answer
        assert deltas == answer

    @pytest.mark.parametrize(
        ("partial", "chunk"),
        [
            ("Partial answer.<|im_end|>", "Partial answer."),
            ("Partial.\n<|python_tag|>{}", None),
            (
                "Kimi opens with <|python_tag|> here",
                "Kimi opens with <|python_tag|> here",
            ),
        ],
    )
    @patch("agentic.agent.agent.litellm")
    def test_the_partial_chunk_of_a_failed_stream_follows_the_rule(
        self, mock_litellm, monkeypatch, partial, chunk
    ):
        monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "true")
        from tests.fixtures.streams import content_chunks, role_chunk

        def failing_stream():
            yield role_chunk()
            yield from content_chunks(partial, fragments=2)
            raise ConnectionError("upstream connection dropped")

        mock_litellm.completion.return_value = failing_stream()
        events: list[dict] = []
        output = Agent(model="gpt-4o-mini").run(
            "question", context=ExecutionContext(on_event=events.append)
        )
        assert output.status.value == "failed"
        chunks = [e["content"] for e in events if e.get("type") == "chunk"]
        assert chunks == ([] if chunk is None else [chunk])


class TestLastStepToolCalls:
    """An upstream that ignores tool_choice "none" on the last step: the
    loop runs no tool, so the call is not stored either (a call without a
    result is refused when the next turn replays the history)."""

    @patch("agentic.agent.agent.litellm")
    def test_a_tool_call_on_the_last_step_is_not_stored(
        self, mock_litellm, monkeypatch, caplog
    ):
        monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "false")
        mock_litellm.get_llm_provider.side_effect = litellm.get_llm_provider
        mock_litellm.completion.return_value = _mock_tool_call_response(
            "lookup", '{"q": "a"}'
        )
        calls: list[dict] = []
        tool = _lookup_tool()
        tool.handler = lambda args, ctx: calls.append(args) or "found"
        with caplog.at_level("WARNING", logger="agentic.agent.agent"):
            output = Agent(model="openai/gpt-4o").run(
                "question", tools={"lookup": tool}, max_steps=1
            )

        assert output.status.is_success(), output.error
        assert mock_litellm.completion.call_args.kwargs["tool_choice"] == "none"
        assert calls == []
        assert output.messages[-1] == {"role": "assistant", "content": None}
        assert not any(m.get("tool_calls") for m in output.messages)
        records = [
            r
            for r in caplog.records
            if r.getMessage() == "last_step_tool_calls_dropped"
        ]
        assert len(records) == 1
        assert records[0].tool_calls == 1

    @patch("agentic.agent.agent.litellm")
    def test_a_streamed_tool_call_on_the_last_step_stores_the_same(
        self, mock_litellm, monkeypatch
    ):
        """The streaming path assembles "" where a plain response has None;
        both store None."""
        monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "true")
        mock_litellm.get_llm_provider.side_effect = litellm.get_llm_provider
        mock_litellm.completion.return_value = _mock_streaming_response(
            tool_calls=[{"name": "lookup", "args": {"q": "a"}}],
            finish_reason="tool_calls",
        )
        output = Agent(model="openai/gpt-4o").run(
            "question", tools={"lookup": _lookup_tool()}, max_steps=1
        )
        assert output.status.is_success(), output.error
        assert output.content is None
        assert output.messages[-1] == {"role": "assistant", "content": None}

    @patch("agentic.agent.agent.litellm")
    def test_a_tool_call_before_the_last_step_is_stored(
        self, mock_litellm, monkeypatch
    ):
        monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "false")
        mock_litellm.get_llm_provider.side_effect = litellm.get_llm_provider
        mock_litellm.completion.side_effect = [
            _mock_tool_call_response("lookup", '{"q": "a"}'),
            _mock_completion_response("done"),
        ]
        output = Agent(model="openai/gpt-4o").run(
            "question", tools={"lookup": _lookup_tool()}, max_steps=2
        )
        assert output.content == "done"
        assert output.messages[-3]["tool_calls"][0]["id"] == "call_1"
        assert output.messages[-2]["role"] == "tool"
