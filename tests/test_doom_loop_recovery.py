"""The ReAct loop recovers from repeated identical tool calls.

Three identical consecutive tool calls (same tool name, same raw argument
string) used to fail the run on the spot, losing its work. Now:

- the first detection appends a notice to the repeated call's tool result,
  clears the repeat window, emits ``doom_loop_warning`` and lets the run go on;
- a second detection in the same run makes the next step the final, tool-less
  answer step (the same mechanism as the ``max_steps`` last step);
- a run that has had a warning and ends without an answer fails with the
  "Doom loop detected" error: on that forced final step, and also on the
  ``max_steps`` or budget last step that ends the run before a second
  detection.

The loop runs in ``run()`` only (``arun``/``stream``/``astream`` make a
single, tool-less LLM call). Within ``run()`` the response is either read from
a plain response or assembled from a stream, so each scenario runs both ways.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agentic import Agent
from agentic.agent.tools import BuiltinTool
from agentic.execution.context import ExecutionContext, TokenBudget

SEARCH_ARGS = '{"q": "same"}'


def _plain_tool_call(name, arguments, call_ids=("call_1",), content=None):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=content,
                    role="assistant",
                    tool_calls=[
                        SimpleNamespace(
                            id=call_id,
                            type="function",
                            function=SimpleNamespace(name=name, arguments=arguments),
                        )
                        for call_id in call_ids
                    ],
                ),
                finish_reason="tool_calls",
            )
        ],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


def _plain_answer(content):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=content, role="assistant", tool_calls=None
                ),
                finish_reason="stop",
            )
        ],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


def _streamed_tool_call(name, arguments, content=None):
    from tests.fixtures.streams import (
        content_chunks,
        fake_stream,
        finish_chunk,
        role_chunk,
        tool_call_chunks,
        usage_chunk,
    )

    return fake_stream(
        role_chunk(),
        *(content_chunks(content, fragments=1) if content else []),
        *tool_call_chunks(name=name, args=json.loads(arguments), frag_count=2),
        finish_chunk("tool_calls"),
        usage_chunk(prompt_tokens=10, completion_tokens=5),
    )


def _streamed_answer(content):
    from tests.fixtures.streams import (
        content_chunks,
        fake_stream,
        finish_chunk,
        role_chunk,
        usage_chunk,
    )

    return fake_stream(
        role_chunk(),
        *content_chunks(content, fragments=2),
        finish_chunk("stop"),
        usage_chunk(prompt_tokens=10, completion_tokens=5),
    )


@pytest.fixture(params=["plain", "streaming"])
def mode(request, monkeypatch):
    """Run each scenario on the plain-response and the streamed path."""
    if request.param == "streaming":
        monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "true")
    return request.param


def _tool_call(mode, name="search", arguments=SEARCH_ARGS, content=None):
    if mode == "streaming":
        # The stream fixture serialises the dict again; normalise so the raw
        # argument strings compare equal across steps either way.
        return _streamed_tool_call(name, arguments, content=content)
    return _plain_tool_call(name, arguments, content=content)


def _answer(mode, content):
    if mode == "streaming":
        return _streamed_answer(content)
    return _plain_answer(content)


def _search_tool(calls: list):
    def handler(args, ctx):
        calls.append(args)
        return "no results"

    return BuiltinTool(
        name="search",
        description="Search",
        input_schema={"type": "object", "properties": {"q": {"type": "string"}}},
        handler=handler,
    )


def _warnings(events):
    return [e for e in events if e.get("type") == "doom_loop_warning"]


def _tool_messages(call):
    return [m for m in call.kwargs["messages"] if m.get("role") == "tool"]


class TestFirstDetectionWarns:
    @patch("agentic.agent.agent.litellm")
    def test_run_continues_and_completes(self, mock_litellm, mode):
        mock_litellm.completion.side_effect = [
            _tool_call(mode),
            _tool_call(mode),
            _tool_call(mode),
            _answer(mode, "Nothing was found."),
        ]
        calls: list = []
        seen: list = []
        ctx = ExecutionContext(on_event=seen.append)

        agent = Agent(model="gpt-4o-mini", system_prompt="You are helpful.")
        output = agent.run(
            "Find it", tools={"search": _search_tool(calls)}, context=ctx
        )

        assert output.status.is_success(), output.error
        assert output.content == "Nothing was found."
        assert output.steps == 4
        assert len(calls) == 3

        warnings = _warnings(output.events)
        assert len(warnings) == 1
        assert warnings[0]["tool_name"] == "search"
        assert warnings[0]["step"] == 3
        assert warnings[0]["detection"] == 1
        assert warnings[0]["forced_final_answer"] is False
        # Which run warned: a sub-agent shares its parent's on_event.
        assert warnings[0]["execution_id"] == ctx.execution_id
        # Delivered to the caller's on_event too, not only collected.
        assert _warnings(seen) == warnings

    @patch("agentic.agent.agent.litellm")
    def test_notice_is_appended_to_the_repeated_tool_result(self, mock_litellm, mode):
        mock_litellm.completion.side_effect = [
            _tool_call(mode),
            _tool_call(mode),
            _tool_call(mode),
            _answer(mode, "Done."),
        ]
        agent = Agent(model="gpt-4o-mini", system_prompt="You are helpful.")
        agent.run("Find it", tools={"search": _search_tool([])})

        fourth = mock_litellm.completion.call_args_list[3]
        tool_msgs = _tool_messages(fourth)
        # The tool's own result stays first, the notice follows it.
        assert tool_msgs[-1]["content"].startswith("no results")
        notice = tool_msgs[-1]["content"]
        assert "search" in notice
        assert "3 times" in notice
        assert "identical arguments" in notice
        # Earlier results are left as they were.
        assert all(m["content"] == "no results" for m in tool_msgs[:-1])
        # The run is not forced to answer yet: tools are still callable.
        assert "tool_choice" not in fourth.kwargs

    @patch("agentic.agent.agent.litellm")
    def test_window_is_cleared_after_a_warning(self, mock_litellm, mode):
        # 3 identical (warning), then 2 more identical: no second detection,
        # because the window started over.
        mock_litellm.completion.side_effect = [
            _tool_call(mode),
            _tool_call(mode),
            _tool_call(mode),
            _tool_call(mode),
            _tool_call(mode),
            _answer(mode, "Done."),
        ]
        agent = Agent(model="gpt-4o-mini", system_prompt="You are helpful.")
        output = agent.run("Find it", tools={"search": _search_tool([])})

        assert output.status.is_success(), output.error
        assert len(_warnings(output.events)) == 1
        assert "tool_choice" not in mock_litellm.completion.call_args_list[-1].kwargs

    @patch("agentic.agent.agent.litellm")
    def test_parallel_identical_calls_in_one_step(self, mock_litellm):
        # Three identical calls in a single step (concurrent-safe tool) count
        # as a repeat as before; the notice goes on exactly one tool result.
        mock_litellm.completion.side_effect = [
            _plain_tool_call("search", SEARCH_ARGS, call_ids=("c1", "c2", "c3")),
            _plain_answer("Done."),
        ]
        tool = _search_tool([])
        tool.is_concurrency_safe = True
        agent = Agent(model="gpt-4o-mini", system_prompt="You are helpful.")
        output = agent.run("Find it", tools={"search": tool})

        assert output.status.is_success(), output.error
        assert len(_warnings(output.events)) == 1
        tool_msgs = _tool_messages(mock_litellm.completion.call_args_list[1])
        assert len(tool_msgs) == 3
        assert sum(m["content"] != "no results" for m in tool_msgs) == 1

    @patch("agentic.agent.agent.litellm")
    def test_notice_on_a_multimodal_tool_result(self, mock_litellm):
        # A tool returning text + an image: the text goes in the tool message
        # (the notice after it), the image in a user message after the tool
        # messages, which the notice leaves alone.
        image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}
        tool = BuiltinTool(
            name="search",
            description="Search",
            input_schema={"type": "object", "properties": {"q": {"type": "string"}}},
            handler=lambda args, ctx: [{"type": "text", "text": "page 1"}, image],
        )
        mock_litellm.completion.side_effect = [
            _plain_tool_call("search", SEARCH_ARGS),
            _plain_tool_call("search", SEARCH_ARGS),
            _plain_tool_call("search", SEARCH_ARGS),
            _plain_answer("Done."),
        ]
        agent = Agent(model="gpt-4o-mini", system_prompt="You are helpful.")
        output = agent.run("Find it", tools={"search": tool})

        assert output.status.is_success(), output.error
        messages = mock_litellm.completion.call_args_list[3].kwargs["messages"]
        last_tool = max(i for i, m in enumerate(messages) if m["role"] == "tool")
        assert messages[last_tool]["content"].startswith("page 1\n[image 1]\n\n[Notice:")
        after = messages[last_tool + 1]
        assert after["role"] == "user"
        assert image in after["content"]
        assert "Notice" not in str(after["content"])
        # The recorded result is what the tool returned, without the notice.
        assert output.tool_calls[-1].result[1] == image


class TestSecondDetectionForcesFinalAnswer:
    @patch("agentic.agent.agent.litellm")
    def test_next_step_is_the_tool_less_final_step(self, mock_litellm, mode):
        mock_litellm.completion.side_effect = [
            *[_tool_call(mode) for _ in range(6)],
            _answer(mode, "Here is what I have."),
        ]
        calls: list = []
        agent = Agent(model="gpt-4o-mini", system_prompt="You are helpful.")
        output = agent.run("Find it", tools={"search": _search_tool(calls)})

        assert output.status.is_success(), output.error
        assert output.content == "Here is what I have."
        assert output.steps == 7
        assert len(calls) == 6

        warnings = _warnings(output.events)
        assert [w["detection"] for w in warnings] == [1, 2]
        assert [w["forced_final_answer"] for w in warnings] == [False, True]
        assert warnings[1]["step"] == 6

        # The final step keeps the tools and forbids their use, as the
        # max_steps last step does on a provider that accepts it.
        final = mock_litellm.completion.call_args_list[6]
        assert final.kwargs["tool_choice"] == "none"
        assert final.kwargs["tools"]
        started = [e for e in output.events if e.get("type") == "step_started"]
        assert (started[-1]["step"], started[-1]["is_last_step"]) == (7, True)
        assert not any(e["is_last_step"] for e in started[:-1])
        # The second notice tells the model tools are off now, scoped to this
        # response: the notice stays in the history a later turn replays.
        notice = _tool_messages(final)[-1]["content"]
        assert "for the rest of this response" in notice
        assert "answer" in notice.lower()

    @patch("agentic.agent.agent.litellm")
    def test_withholds_tools_where_tool_choice_none_is_not_accepted(self, mock_litellm):
        mock_litellm.completion.side_effect = [
            *[_plain_tool_call("search", SEARCH_ARGS) for _ in range(6)],
            _plain_answer("Here is what I have."),
        ]
        agent = Agent(model="ollama/llama3", system_prompt="You are helpful.")
        output = agent.run("Find it", tools={"search": _search_tool([])})

        assert output.status.is_success(), output.error
        final = mock_litellm.completion.call_args_list[6]
        assert "tools" not in final.kwargs
        assert "tool_choice" not in final.kwargs


class TestFinalStepWithoutAnswerFails:
    @patch("agentic.agent.agent.litellm")
    def test_tool_call_on_the_final_step_fails_the_run(self, mock_litellm, mode):
        # The model ignores tool_choice="none" and calls the tool again: the
        # call is not run, there is no answer, and the run fails as before.
        mock_litellm.completion.side_effect = [
            *[_tool_call(mode) for _ in range(7)],
        ]
        calls: list = []
        agent = Agent(model="gpt-4o-mini", system_prompt="You are helpful.")
        output = agent.run("Find it", tools={"search": _search_tool(calls)})

        assert output.status.value == "failed"
        assert "Doom loop detected" in output.error
        assert output.content is None
        assert output.steps == 7
        assert len(calls) == 6
        assert len(_warnings(output.events)) == 2

    @patch("agentic.agent.agent.litellm")
    def test_empty_answer_on_the_final_step_fails_the_run(self, mock_litellm, mode):
        mock_litellm.completion.side_effect = [
            *[_tool_call(mode) for _ in range(6)],
            _answer(mode, ""),
        ]
        agent = Agent(model="gpt-4o-mini", system_prompt="You are helpful.")
        output = agent.run("Find it", tools={"search": _search_tool([])})

        assert output.status.value == "failed"
        assert "Doom loop detected" in output.error

    @patch("agentic.agent.agent.litellm")
    def test_empty_answer_on_an_ordinary_last_step_still_completes(self, mock_litellm):
        # Only a final step forced by the guard turns "no answer" into a
        # failure; max_steps alone keeps today's behaviour.
        mock_litellm.completion.side_effect = [
            _plain_tool_call("search", '{"q": "a"}'),
            _plain_answer(""),
        ]
        agent = Agent(model="gpt-4o-mini", system_prompt="You are helpful.")
        output = agent.run("Find it", tools={"search": _search_tool([])}, max_steps=2)

        assert output.status.is_success()
        assert not _warnings(output.events)


DOOM_LOOP_ERROR = "Doom loop detected: 3 identical tool calls in a row"


class TestRunEndingAfterAWarningWithoutAnswerFails:
    """After a first detection, a run that ends without an answer fails.

    The first detection is at step 3. With a small ``max_steps`` (4 to 6) or
    a token budget that runs out, the run ends on the ordinary last step
    before a second detection can force one. A model still stuck there
    answers nothing (its tool call on the last step is dropped); that run
    must fail as the guard used to fail it, not complete without content.
    """

    @pytest.mark.parametrize("max_steps", [4, 5, 6])
    @patch("agentic.agent.agent.litellm")
    def test_max_steps_last_step_with_a_tool_call_fails(
        self, mock_litellm, mode, max_steps
    ):
        mock_litellm.completion.side_effect = [
            _tool_call(mode) for _ in range(max_steps)
        ]
        calls: list = []
        agent = Agent(model="gpt-4o-mini", system_prompt="You are helpful.")
        output = agent.run(
            "Find it", tools={"search": _search_tool(calls)}, max_steps=max_steps
        )

        assert output.status.value == "failed"
        assert output.error.startswith(DOOM_LOOP_ERROR)
        assert output.content is None
        assert output.steps == max_steps
        assert len(calls) == max_steps - 1  # the last step's call is not run
        assert len(_warnings(output.events)) == 1

    @patch("agentic.agent.agent.litellm")
    def test_max_steps_last_step_with_an_empty_answer_fails(self, mock_litellm, mode):
        mock_litellm.completion.side_effect = [
            *[_tool_call(mode) for _ in range(3)],
            _answer(mode, ""),
        ]
        agent = Agent(model="gpt-4o-mini", system_prompt="You are helpful.")
        output = agent.run("Find it", tools={"search": _search_tool([])}, max_steps=4)

        assert output.status.value == "failed"
        assert output.error.startswith(DOOM_LOOP_ERROR)

    @patch("agentic.agent.agent.litellm")
    def test_max_steps_last_step_with_an_answer_completes(self, mock_litellm, mode):
        mock_litellm.completion.side_effect = [
            *[_tool_call(mode) for _ in range(3)],
            _answer(mode, "Here is what I have."),
        ]
        agent = Agent(model="gpt-4o-mini", system_prompt="You are helpful.")
        output = agent.run("Find it", tools={"search": _search_tool([])}, max_steps=4)

        assert output.status.is_success(), output.error
        assert output.content == "Here is what I have."

    @patch("agentic.agent.agent.litellm")
    def test_budget_last_step_with_a_tool_call_fails(self, mock_litellm, mode):
        # Each step reports 15 tokens: a 45-token budget is spent by the step
        # that triggers the first detection, so step 4 is the last step.
        mock_litellm.completion.side_effect = [_tool_call(mode) for _ in range(4)]
        calls: list = []
        ctx = ExecutionContext(budget=TokenBudget(max_tokens=45))
        agent = Agent(model="gpt-4o-mini", system_prompt="You are helpful.")
        output = agent.run(
            "Find it", tools={"search": _search_tool(calls)}, context=ctx
        )

        assert output.status.value == "failed"
        assert output.error.startswith(DOOM_LOOP_ERROR)
        assert output.content is None
        assert output.steps == 4
        assert len(calls) == 3
        started = [e for e in output.events if e.get("type") == "step_started"]
        assert started[-1]["is_last_step"] is True
        assert len(_warnings(output.events)) == 1

    @patch("agentic.agent.agent.litellm")
    def test_budget_last_step_with_an_answer_completes(self, mock_litellm, mode):
        mock_litellm.completion.side_effect = [
            *[_tool_call(mode) for _ in range(3)],
            _answer(mode, "Here is what I have."),
        ]
        ctx = ExecutionContext(budget=TokenBudget(max_tokens=45))
        agent = Agent(model="gpt-4o-mini", system_prompt="You are helpful.")
        output = agent.run("Find it", tools={"search": _search_tool([])}, context=ctx)

        assert output.status.is_success(), output.error
        assert output.content == "Here is what I have."

    @pytest.mark.parametrize("max_steps", [4, 7])
    @patch("agentic.agent.agent.litellm")
    def test_whitespace_beside_the_last_step_tool_call_fails(
        self, mock_litellm, mode, max_steps
    ):
        # Open-weight models often send "\n\n" before a tool call. On the
        # last step the call is dropped and only that whitespace is left,
        # which is no answer: 4 ends on max_steps after one warning, 7 on the
        # final step forced by the second.
        mock_litellm.completion.side_effect = [
            _tool_call(mode, content="\n\n") for _ in range(max_steps)
        ]
        agent = Agent(model="gpt-4o-mini", system_prompt="You are helpful.")
        output = agent.run(
            "Find it", tools={"search": _search_tool([])}, max_steps=max_steps
        )

        assert output.status.value == "failed"
        assert output.error.startswith(DOOM_LOOP_ERROR)

    @patch("agentic.agent.agent.litellm")
    def test_whitespace_answer_after_a_warning_fails(self, mock_litellm, mode):
        mock_litellm.completion.side_effect = [
            *[_tool_call(mode) for _ in range(3)],
            _answer(mode, "  \n"),
        ]
        agent = Agent(model="gpt-4o-mini", system_prompt="You are helpful.")
        output = agent.run("Find it", tools={"search": _search_tool([])})

        assert output.status.value == "failed"
        assert output.error.startswith(DOOM_LOOP_ERROR)

    @patch("agentic.agent.agent.litellm")
    def test_empty_answer_on_an_ordinary_step_after_a_warning_fails(
        self, mock_litellm, mode
    ):
        # The model stops calling tools after the notice but answers nothing:
        # the run still ends without an answer after being stuck.
        mock_litellm.completion.side_effect = [
            *[_tool_call(mode) for _ in range(3)],
            _answer(mode, ""),
        ]
        agent = Agent(model="gpt-4o-mini", system_prompt="You are helpful.")
        output = agent.run("Find it", tools={"search": _search_tool([])})

        assert output.status.value == "failed"
        assert output.error.startswith(DOOM_LOOP_ERROR)


class TestDistinctCallsAreNotFlagged:
    @patch("agentic.agent.agent.litellm")
    def test_different_arguments_never_warn(self, mock_litellm, mode):
        mock_litellm.completion.side_effect = [
            _tool_call(mode, arguments='{"q": "a"}'),
            _tool_call(mode, arguments='{"q": "b"}'),
            _tool_call(mode, arguments='{"q": "a"}'),
            _answer(mode, "Done."),
        ]
        agent = Agent(model="gpt-4o-mini", system_prompt="You are helpful.")
        output = agent.run("Find it", tools={"search": _search_tool([])})

        assert output.status.is_success(), output.error
        assert not _warnings(output.events)
