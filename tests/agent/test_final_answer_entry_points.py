"""The final-answer rule (``agentic.llm.clean_final_answer``) on every entry
point, not only ``run()``: ``stream()``, ``astream()`` and ``arun()`` yield,
return and store the cleaned answer, and withhold tool-call markup with a
``final_answer_withheld`` event."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agentic import Agent
from agentic.execution.context import ExecutionContext
from tests.fixtures.streams import (
    FakeChoice,
    FakeChunk,
    FakeDelta,
    fake_stream,
    finish_chunk,
    role_chunk,
    usage_chunk,
)

MODEL = "openai/gpt-4o"

# An answer that ends in an end-of-turn token cut across two deltas.
END_OF_TURN = ["Hello ", "world.<|im", "_end|>"]
# A tool call the model wrote as text, on its own line. Invented arguments.
MARKUP = [
    "Let me search.\n<|tool_calls_",
    "section_begin|><|tool_call_begin|>functions.search:0",
    '<|tool_call_argument_begin|>{"q": "invented"}<|tool_call_end|>',
]
# A complete Kimi call after prose on the same line, cut across deltas.
INLINE = [
    "Let me search. <|tool_calls_",
    "section_begin|><|tool_call_begin|>functions.search:0",
    '<|tool_call_argument_begin|>{"q": "invented"}<|tool_call_end|>',
]
# A single token quoted after text on the same line: an answer, shipped as
# written.
QUOTED = ["Kimi opens a call with ", "<|tool_call_begin|>", " in its template."]
# A tail held until the stream ends (it may still become a token).
HELD_TAIL = ["Use a ", "<"]


def _chunks(deltas: list[str]) -> list[FakeChunk]:
    return [
        role_chunk(),
        *(FakeChunk(choices=[FakeChoice(delta=FakeDelta(content=d))]) for d in deltas),
        finish_chunk("stop"),
        usage_chunk(prompt_tokens=3, completion_tokens=4),
    ]


def _run_stream(agent: Agent, context: ExecutionContext, received: list[str]):
    chunks: list[str] = []
    stream = agent.stream("hi", context=context, on_content_delta=received.append)
    while True:
        try:
            chunks.append(next(stream))
        except StopIteration as stop:
            return chunks, stop.value


@pytest.mark.parametrize(
    ("deltas", "expected", "shown"),
    [
        (END_OF_TURN, "Hello world.", "Hello world."),
        (QUOTED, "".join(QUOTED), "".join(QUOTED)),
        (HELD_TAIL, "Use a <", "Use a <"),
        (MARKUP, None, "Let me search.\n"),
        (INLINE, None, "Let me search. "),
    ],
    ids=["end_of_turn", "quoted", "held_tail", "markup", "inline"],
)
class TestEntryPoints:
    @patch("agentic.agent.agent.litellm")
    def test_stream(self, mock_litellm, deltas, expected, shown):
        mock_litellm.completion.return_value = fake_stream(*_chunks(deltas))
        events: list[dict] = []
        received: list[str] = []
        chunks, output = _run_stream(
            Agent(model=MODEL), ExecutionContext(on_event=events.append), received
        )

        assert output.status.is_success(), output.error
        assert output.content == expected
        assert output.messages[-1] == {"role": "assistant", "content": expected}
        assert "".join(chunks) == shown
        assert received == chunks
        withheld = [e for e in events if e["type"] == "final_answer_withheld"]
        assert len(withheld) == (1 if expected is None else 0)

    @pytest.mark.asyncio
    @patch("agentic.agent.agent.litellm")
    async def test_astream(self, mock_litellm, deltas, expected, shown):
        async def completion(**kwargs):
            async def chunks():
                for chunk in _chunks(deltas):
                    yield chunk

            return chunks()

        mock_litellm.acompletion.side_effect = completion
        events: list[dict] = []
        chunks = [
            c
            async for c in Agent(model=MODEL).astream(
                "hi", context=ExecutionContext(on_event=events.append)
            )
        ]

        assert "".join(chunks) == shown
        withheld = [e for e in events if e["type"] == "final_answer_withheld"]
        assert len(withheld) == (1 if expected is None else 0)

    @pytest.mark.asyncio
    @patch("agentic.agent.agent.litellm")
    async def test_arun(self, mock_litellm, deltas, expected, shown):
        async def completion(**kwargs):
            message = SimpleNamespace(content="".join(deltas))
            return SimpleNamespace(
                choices=[SimpleNamespace(message=message)], usage=None
            )

        mock_litellm.acompletion.side_effect = completion
        events: list[dict] = []
        output = await Agent(model=MODEL).arun(
            "hi", context=ExecutionContext(on_event=events.append)
        )

        assert output.status.is_success(), output.error
        assert output.content == expected
        assert output.messages[-1] == {"role": "assistant", "content": expected}
        withheld = [e for e in events if e["type"] == "final_answer_withheld"]
        assert len(withheld) == (1 if expected is None else 0)
