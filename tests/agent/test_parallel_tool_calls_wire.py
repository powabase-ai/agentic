"""``Agent(parallel_tool_calls=...)`` on the wire, HTTP mocked at
``httpx.Client.send``: a model litellm would refuse it for runs without it,
and ``response_format`` keeps its forced tool choice on Claude."""

from __future__ import annotations

import json
from unittest.mock import patch

import httpx
import pytest

from agentic import Agent
from agentic.agent.tools import BuiltinTool
from agentic.execution.status import ExecutionStatus


def _echo_tool() -> BuiltinTool:
    return BuiltinTool(
        name="echo",
        description="echo",
        input_schema={"type": "object", "properties": {}},
        handler=lambda args, ctx: "ok",
    )


def _openai_reply(model: str, *, tool_call: bool) -> dict:
    message: dict = {"role": "assistant", "content": "done"}
    if tool_call:
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "echo", "arguments": "{}"},
                }
            ],
        }
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": model,
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls" if tool_call else "stop",
                "message": message,
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def _scripted(answers: list[dict]):
    """Answers the n-th POST with ``answers[n]`` and records it."""
    sent: list[httpx.Request] = []

    def send(self, request, *args, **kwargs):
        if request.method != "POST":  # a model-list lookup: nothing to say
            return httpx.Response(404, json={}, request=request)
        sent.append(request)
        return httpx.Response(200, json=answers[len(sent) - 1], request=request)

    return sent, patch.object(httpx.Client, "send", send)


# OpenAI shut o3-mini and o4-mini down: under those names an OpenAI call now
# runs gpt-5.4-mini (see test_retired_models). Azure still serves them.
@pytest.mark.parametrize("model", ["azure/o3-mini", "azure/o4-mini"])
def test_an_o_series_run_goes_out_without_the_setting(monkeypatch, model):
    """The o-series takes no parallel_tool_calls (litellm raises
    UnsupportedParamsError on OpenAI before sending anything); the run must
    not fail."""
    monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "false")
    monkeypatch.setenv("AZURE_API_KEY", "azure-test-not-real")
    monkeypatch.setenv("AZURE_API_BASE", "https://example.openai.azure.com")
    monkeypatch.setenv("AZURE_API_VERSION", "2025-04-01-preview")
    sent, p = _scripted(
        [_openai_reply(model, tool_call=True), _openai_reply(model, tool_call=False)]
    )
    with p:
        output = Agent(model=model, parallel_tool_calls=False).run(
            "hi", tools={"echo": _echo_tool()}, max_steps=3
        )

    assert output.status == ExecutionStatus.COMPLETED, output.error
    assert len(sent) == 2
    assert all("parallel_tool_calls" not in json.loads(r.content) for r in sent)


def test_gpt_4o_gets_the_setting(monkeypatch):
    monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "false")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    sent, p = _scripted(
        [
            _openai_reply("gpt-4o", tool_call=True),
            _openai_reply("gpt-4o", tool_call=False),
        ]
    )
    with p:
        output = Agent(model="openai/gpt-4o", parallel_tool_calls=False).run(
            "hi", tools={"echo": _echo_tool()}, max_steps=3
        )

    assert output.status == ExecutionStatus.COMPLETED, output.error
    assert [json.loads(r.content)["parallel_tool_calls"] for r in sent] == [
        False,
        False,
    ]


def test_response_format_keeps_its_forced_tool_choice_on_claude(monkeypatch):
    """On this Claude model litellm sends response_format as a forced
    json_tool_call; parallel_tool_calls would replace that tool_choice with
    {"type": "auto", "disable_parallel_tool_use": true}."""
    monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "false")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-not-real")
    model = "anthropic/claude-3-5-sonnet-20241022"
    reply = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-3-5-sonnet-20241022",
        "content": [
            {
                "type": "tool_use",
                "id": "toolu_1",
                "name": "json_tool_call",
                "input": {"answer": "x"},
            }
        ],
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }
    sent, p = _scripted([reply])
    schema = {
        "type": "json_schema",
        "json_schema": {
            "name": "answer",
            "schema": {
                "type": "object",
                "properties": {"answer": {"type": "string"}},
                "required": ["answer"],
            },
        },
    }
    with p:
        Agent(model=model, parallel_tool_calls=False).run(
            "hi",
            tools={"echo": _echo_tool()},
            max_steps=3,
            response_format=schema,
        )

    body = json.loads(sent[0].content)
    assert body["tool_choice"] == {"type": "tool", "name": "json_tool_call"}
