"""Tool-call arguments are checked against the tool's JSON schema before the
tool runs.

A call whose arguments clearly do not fit the schema gets a tool error naming
the valid parameters instead of running the tool: a permissive server would
otherwise answer the malformed call with the same unhelpful result every
time, and the model repeats it. The check must not change any call that
works today, so it is conservative:

- a key listed in ``required`` that is missing is rejected;
- unknown keys are rejected only when *none* of the provided keys is a known
  property, whatever ``additionalProperties`` says (servers that publish
  ``additionalProperties: false`` commonly strip unknown keys instead of
  refusing them), unless the schema explicitly allows extras;
- arguments that are not valid JSON are reported as such when the schema
  requires a key (an all-optional tool runs with ``{}`` as before);
- a schema without ``properties`` is checked for ``required`` only.

It runs on the arguments the tool will receive, after PreToolUse hooks, and
``AGENT_TOOL_ARGUMENT_CHECK`` set to ``false``, ``0``, ``off`` or ``no`` turns
it off.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agentic import Agent
from agentic.agent.hooks import HookConfig
from agentic.agent.tools import (
    BuiltinTool,
    DelegateTool,
    KnowledgeSearchTool,
    McpTool,
    check_arguments,
)

SEARCH_SCHEMA = {
    "type": "object",
    "properties": {
        "query": {"type": "string"},
        "limit": {"type": "integer"},
    },
}
SEARCH_SCHEMA_REQUIRED = {**SEARCH_SCHEMA, "required": ["query"]}


def _tool_call(name, arguments):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=None,
                    role="assistant",
                    tool_calls=[
                        SimpleNamespace(
                            id="call_1",
                            type="function",
                            function=SimpleNamespace(name=name, arguments=arguments),
                        )
                    ],
                ),
                finish_reason="tool_calls",
            )
        ],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


def _answer(content):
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


def _streamed_tool_call(name, arguments):
    """The same call assembled from a stream, the raw argument string split
    across chunks as a provider sends it (also when it is not valid JSON)."""
    from tests.fixtures.streams import (
        FakeChoice,
        FakeChunk,
        FakeDelta,
        FakeFunction,
        FakeToolCallDelta,
        fake_stream,
        finish_chunk,
        role_chunk,
        usage_chunk,
    )

    def delta(**function):
        return FakeChunk(
            choices=[
                FakeChoice(
                    delta=FakeDelta(
                        tool_calls=[
                            FakeToolCallDelta(
                                index=0,
                                id="call_1" if "name" in function else None,
                                function=FakeFunction(**function),
                            )
                        ]
                    )
                )
            ]
        )

    middle = len(arguments) // 2
    return fake_stream(
        role_chunk(),
        delta(name=name, arguments=""),
        delta(arguments=arguments[:middle]),
        delta(arguments=arguments[middle:]),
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
    """Run a scenario on the plain-response and the streamed path."""
    if request.param == "streaming":
        monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "true")
    return request.param


def _run_one_call(schema, arguments, *, hooks=None, tool_cls=BuiltinTool, mode="plain"):
    """Run one tool call through Agent.run; return (handler calls, output,
    the tool message the model was sent next). ``mode="streaming"`` sends the
    responses as streams (the caller sets AGENT_LLM_STREAMING_ENABLED, as the
    ``mode`` fixture does)."""
    calls: list = []
    tool = tool_cls(
        name="search",
        description="Search",
        input_schema=schema,
        handler=lambda args, ctx: calls.append(args) or "found it",
    )
    with patch("agentic.agent.agent.litellm") as mock_litellm:
        if mode == "streaming":
            responses = [
                _streamed_tool_call("search", arguments),
                _streamed_answer("Done."),
            ]
        else:
            responses = [_tool_call("search", arguments), _answer("Done.")]
        mock_litellm.completion.side_effect = responses
        agent = Agent(model="gpt-4o-mini", system_prompt="You are helpful.")
        output = agent.run("Find it", tools={"search": tool}, hooks=hooks)
        second = mock_litellm.completion.call_args_list[1]
    tool_msg = [m for m in second.kwargs["messages"] if m.get("role") == "tool"][-1]
    return calls, output, tool_msg


def _http_pre_tool_hook():
    return [
        HookConfig(
            event="PreToolUse",
            matcher="search",
            type="http",
            config={"url": "https://example.com/hook"},
        )
    ]


def _hook_response(body):
    return MagicMock(status_code=200, json=MagicMock(return_value=body))


class TestThroughTheLoop:
    """Each case on the plain-response and the streamed path, except invalid
    JSON: a stream whose tool-call arguments do not parse is treated as
    truncated before any tool runs (``StreamTruncationError``), so invalid
    JSON reaches the check only on the plain path."""

    def test_unknown_keys_only_returns_an_error_naming_valid_params(self, mode):
        calls, output, tool_msg = _run_one_call(
            SEARCH_SCHEMA, '{"query_string": "x"}', mode=mode
        )

        assert calls == []  # the tool was not invoked
        assert output.status.is_success()
        content = tool_msg["content"]
        assert content.startswith("Error:")
        assert "query_string" in content
        assert "query" in content and "limit" in content
        assert output.tool_calls[0].result == content

    def test_garbled_key_is_rejected(self, mode):
        # A key with a stray quote/backslash the model produced.
        calls, _, tool_msg = _run_one_call(
            SEARCH_SCHEMA, '{"query\\"": "x"}', mode=mode
        )

        assert calls == []
        assert tool_msg["content"].startswith("Error:")

    def test_missing_required_key_returns_an_error(self, mode):
        calls, _, tool_msg = _run_one_call(
            SEARCH_SCHEMA_REQUIRED, '{"limit": 5}', mode=mode
        )

        assert calls == []
        content = tool_msg["content"]
        assert content.startswith("Error:")
        assert "missing required" in content
        assert "query" in content

    def test_empty_arguments_with_a_required_key_are_rejected(self, mode):
        calls, _, tool_msg = _run_one_call(SEARCH_SCHEMA_REQUIRED, "{}", mode=mode)

        assert calls == []
        assert "missing required" in tool_msg["content"]

    def test_invalid_json_is_reported_as_invalid_json(self):
        calls, output, tool_msg = _run_one_call(SEARCH_SCHEMA_REQUIRED, '{"query": ')

        assert calls == []
        content = tool_msg["content"]
        assert content.startswith("Error: the arguments are not valid JSON (")
        assert "Send a JSON object with: query (required), limit" in content
        assert "missing required" not in content
        assert output.tool_calls[0].result == content

    def test_invalid_json_reason_reads_cleanly(self):
        # json's message for a cut-off string already ends in "starting at".
        _, _, tool_msg = _run_one_call(SEARCH_SCHEMA_REQUIRED, '{"query": "x')

        content = tool_msg["content"]
        assert "Unterminated string starting at" in content
        assert "at at" not in content
        assert "line 1 column" in content

    def test_invalid_json_without_properties_keeps_todays_behaviour(self):
        # No properties to name: the tool runs with {} as before.
        calls, _, tool_msg = _run_one_call({"type": "object"}, '{"query": ')

        assert calls == [{}]
        assert tool_msg["content"] == "found it"

    def test_valid_call_with_extra_keys_allowed_by_the_schema_runs(self, mode):
        calls, output, tool_msg = _run_one_call(
            SEARCH_SCHEMA_REQUIRED, '{"query": "x", "verbose": true}', mode=mode
        )

        assert calls == [{"query": "x", "verbose": True}]
        assert tool_msg["content"] == "found it"
        assert output.status.is_success()

    def test_extra_key_next_to_a_known_one_runs_even_when_extras_are_forbidden(
        self, mode
    ):
        # Servers that publish additionalProperties: false often strip unknown
        # keys rather than refuse them, so such a call works today and must
        # keep working, unchanged.
        schema = {**SEARCH_SCHEMA_REQUIRED, "additionalProperties": False}
        calls, _, tool_msg = _run_one_call(
            schema, '{"query": "x", "verbose": true}', mode=mode
        )

        assert calls == [{"query": "x", "verbose": True}]
        assert tool_msg["content"] == "found it"

    def test_unknown_only_is_rejected_when_extras_are_forbidden(self, mode):
        schema = {**SEARCH_SCHEMA, "additionalProperties": False}
        calls, _, tool_msg = _run_one_call(schema, '{"verbose": true}', mode=mode)

        assert calls == []
        assert "verbose" in tool_msg["content"]

    def test_empty_arguments_without_required_keys_run(self, mode):
        calls, _, tool_msg = _run_one_call(SEARCH_SCHEMA, "{}", mode=mode)

        assert calls == [{}]
        assert tool_msg["content"] == "found it"

    def test_invalid_json_without_required_keys_keeps_todays_behaviour(self):
        # Properties but no `required`: an all-optional tool runs with {} as
        # it did before the check, whatever the JSON looked like.
        calls, _, tool_msg = _run_one_call(SEARCH_SCHEMA, '{"query": ')

        assert calls == [{}]
        assert tool_msg["content"] == "found it"

    def test_invalid_json_with_an_empty_required_list_keeps_todays_behaviour(self):
        schema = {**SEARCH_SCHEMA, "required": []}
        calls, _, tool_msg = _run_one_call(schema, '{"query": ')

        assert calls == [{}]
        assert tool_msg["content"] == "found it"

    def test_invalid_json_with_required_but_no_properties_is_reported(self):
        schema = {"type": "object", "required": ["query"]}
        calls, _, tool_msg = _run_one_call(schema, '{"query": ')

        assert calls == []
        content = tool_msg["content"]
        assert content.startswith("Error: the arguments are not valid JSON (")
        assert "query" in content


class TestAfterPreToolUseHooks:
    """The check sees the arguments the tool will receive."""

    @patch("agentic.agent.hooks.requests.post")
    def test_a_hook_that_injects_a_required_key_lets_the_tool_run(self, mock_post):
        mock_post.return_value = _hook_response(
            {"action": "allow", "modified_input": {"query": "injected"}}
        )
        calls, _, tool_msg = _run_one_call(
            SEARCH_SCHEMA_REQUIRED, "{}", hooks=_http_pre_tool_hook()
        )

        assert mock_post.called  # the hook ran
        assert calls == [{"query": "injected"}]
        assert tool_msg["content"] == "found it"

    @patch("agentic.agent.hooks.requests.post")
    def test_a_hook_that_drops_a_required_key_is_checked(self, mock_post):
        mock_post.return_value = _hook_response(
            {"action": "allow", "modified_input": {"limit": 1}}
        )
        calls, _, tool_msg = _run_one_call(
            SEARCH_SCHEMA_REQUIRED, '{"query": "x"}', hooks=_http_pre_tool_hook()
        )

        assert calls == []
        assert "missing required" in tool_msg["content"]

    @patch("agentic.agent.hooks.requests.post")
    def test_a_hook_that_replaces_invalid_json_lets_the_tool_run(self, mock_post):
        mock_post.return_value = _hook_response(
            {"action": "allow", "modified_input": {"query": "fixed"}}
        )
        calls, _, _ = _run_one_call(
            SEARCH_SCHEMA_REQUIRED, '{"query": ', hooks=_http_pre_tool_hook()
        )

        assert calls == [{"query": "fixed"}]

    @patch("agentic.agent.hooks.requests.post")
    def test_a_hook_runs_on_a_call_the_check_would_refuse(self, mock_post):
        mock_post.return_value = _hook_response({"action": "allow"})
        calls, _, tool_msg = _run_one_call(
            SEARCH_SCHEMA_REQUIRED, "{}", hooks=_http_pre_tool_hook()
        )

        assert mock_post.called
        assert calls == []
        assert "missing required" in tool_msg["content"]


class TestKillSwitch:
    @pytest.mark.parametrize(
        "value", ["false", "0", "off", "no", "FALSE", "Off", "NO", " false "]
    )
    def test_disabled_runs_every_call_as_before(self, monkeypatch, value):
        monkeypatch.setenv("AGENT_TOOL_ARGUMENT_CHECK", value)

        calls, _, tool_msg = _run_one_call(SEARCH_SCHEMA_REQUIRED, '{"q": "x"}')
        assert calls == [{"q": "x"}]
        assert tool_msg["content"] == "found it"

        calls, _, _ = _run_one_call(SEARCH_SCHEMA_REQUIRED, '{"query": ')
        assert calls == [{}]

    @pytest.mark.parametrize("value", [None, "true", "1", "", "on", "yes", "TRUE"])
    def test_enabled_by_default(self, monkeypatch, value):
        if value is None:
            monkeypatch.delenv("AGENT_TOOL_ARGUMENT_CHECK", raising=False)
        else:
            monkeypatch.setenv("AGENT_TOOL_ARGUMENT_CHECK", value)

        calls, _, tool_msg = _run_one_call(SEARCH_SCHEMA_REQUIRED, '{"q": "x"}')
        assert calls == []
        assert tool_msg["content"].startswith("Error:")


class TestValidateInputOverride:
    def test_default_validate_input_accepts_everything(self):
        tool = BuiltinTool(
            name="t", description="", input_schema=SEARCH_SCHEMA_REQUIRED
        )
        assert tool.validate_input({}) == (True, None)

    def test_an_override_still_runs_first(self):
        class Strict(BuiltinTool):
            def validate_input(self, arguments):
                return False, "custom refusal"

        calls, _, tool_msg = _run_one_call(
            SEARCH_SCHEMA_REQUIRED, '{"query": "x"}', tool_cls=Strict
        )
        assert calls == []
        assert "custom refusal" in tool_msg["content"]


class TestCheckArguments:
    def test_valid_arguments_pass(self):
        assert check_arguments(SEARCH_SCHEMA_REQUIRED, {"query": "x"}) is None
        assert check_arguments(SEARCH_SCHEMA, {"query": "x", "limit": 2}) is None

    def test_unknown_only(self):
        error = check_arguments(SEARCH_SCHEMA, {"article2": "x"})
        assert error is not None
        assert "article2" in error
        assert "query" in error and "limit" in error

    def test_unknown_and_missing_required_both_reported(self):
        error = check_arguments(SEARCH_SCHEMA_REQUIRED, {"query_string": "x"})
        assert "query_string" in error
        assert "missing required" in error

    @pytest.mark.parametrize("extras", [{}, {"additionalProperties": False}])
    def test_mixed_known_and_unknown_pass(self, extras):
        schema = {**SEARCH_SCHEMA, **extras}
        assert check_arguments(schema, {"query": "x", "extra": 1}) is None

    @pytest.mark.parametrize(
        "extras",
        [
            {"additionalProperties": True},
            {"additionalProperties": {"type": "string"}},
            {"patternProperties": {"^x_": {"type": "string"}}},
        ],
    )
    def test_unknown_only_passes_when_extras_are_explicitly_allowed(self, extras):
        assert check_arguments({**SEARCH_SCHEMA, **extras}, {"x_other": "y"}) is None

    @pytest.mark.parametrize(
        "keyword",
        [
            "anyOf",
            "oneOf",
            "allOf",
            "dependencies",
            "dependentSchemas",
            "unevaluatedProperties",
        ],
    )
    def test_unknown_check_skipped_for_composed_schemas(self, keyword):
        value = (
            [{"properties": {"other": {"type": "string"}}}]
            if keyword.endswith("Of")
            else {"type": "string"}
            if keyword == "unevaluatedProperties"
            else {"query": {"properties": {"other": {"type": "string"}}}}
        )
        schema = {**SEARCH_SCHEMA, keyword: value}
        assert check_arguments(schema, {"other": "y"}) is None

    def test_required_still_checked_for_composed_schemas(self):
        schema = {**SEARCH_SCHEMA_REQUIRED, "anyOf": [{}]}
        assert "missing required" in check_arguments(schema, {"limit": 1})

    @pytest.mark.parametrize(
        "schema",
        [
            {},
            {"type": "object"},
            {"type": "object", "properties": {}},
            {"type": "object", "properties": "not-a-dict"},
        ],
    )
    def test_schemas_without_properties_are_not_checked(self, schema):
        assert check_arguments(schema, {"anything": 1}) is None

    def test_required_checked_without_properties(self):
        # `required` alone still states what must be there.
        schema = {"type": "object", "required": ["task"]}
        assert "missing required" in check_arguments(schema, {})

    @pytest.mark.parametrize("arguments", [None, [], "text", 3])
    def test_non_object_arguments_are_not_checked(self, arguments):
        assert check_arguments(SEARCH_SCHEMA_REQUIRED, arguments) is None

    def test_malformed_required_is_ignored(self):
        schema = {**SEARCH_SCHEMA, "required": "query"}
        assert check_arguments(schema, {"limit": 1}) is None


class TestToolTypeSchemas:
    """The default schemas of the built-in tool types under the check."""

    def test_mcp_tool_with_the_default_schema_accepts_anything(self):
        # An MCP server that publishes no inputSchema gets {"type": "object"}.
        tool = McpTool(name="t", description="", input_schema={"type": "object"})
        assert check_arguments(tool.input_schema, {"whatever": 1}) is None

    def test_mcp_tool_with_a_permissive_schema(self):
        # No `required`, no `additionalProperties`: only an all-unknown call
        # is refused.
        tool = McpTool(name="t", description="", input_schema=SEARCH_SCHEMA)
        assert check_arguments(tool.input_schema, {"query": "x", "extra": 1}) is None
        assert check_arguments(tool.input_schema, {}) is None
        assert check_arguments(tool.input_schema, {"query_string": "x"}) is not None

    def test_knowledge_search_tool_default_schema(self):
        tool = KnowledgeSearchTool(name="kb", description="")
        assert check_arguments(tool.input_schema, {"query": "x"}) is None
        assert "query" in check_arguments(tool.input_schema, {"q": "x"})

    def test_delegate_tool_default_schema(self):
        tool = DelegateTool(name="d", description="")
        assert check_arguments(tool.input_schema, {"task": "x"}) is None
        assert check_arguments(tool.input_schema, {}) is not None
