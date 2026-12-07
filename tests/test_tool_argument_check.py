"""Tool-call arguments are checked against the tool's JSON schema before the
tool runs.

A call whose argument keys clearly do not fit the schema gets a tool error
naming the valid parameters instead of running the tool: a permissive server
would otherwise answer the malformed call with the same unhelpful result every
time, and the model repeats it. The check is conservative so calls that
today's schemas allow still run:

- a key listed in ``required`` that is missing is always rejected;
- unknown keys are rejected when the schema forbids extras
  (``additionalProperties: false``), or when *none* of the provided keys is a
  known property and the schema does not explicitly allow extras;
- a schema without ``properties`` is not checked at all.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agentic import Agent
from agentic.agent.tools import (
    BuiltinTool,
    CustomTool,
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


def _run_one_call(schema, arguments):
    """Run one tool call through Agent.run; return (handler calls, output,
    the tool message the model was sent next)."""
    calls: list = []
    tool = BuiltinTool(
        name="search",
        description="Search",
        input_schema=schema,
        handler=lambda args, ctx: calls.append(args) or "found it",
    )
    with patch("agentic.agent.agent.litellm") as mock_litellm:
        mock_litellm.completion.side_effect = [
            _tool_call("search", arguments),
            _answer("Done."),
        ]
        agent = Agent(model="gpt-4o-mini", system_prompt="You are helpful.")
        output = agent.run("Find it", tools={"search": tool})
        second = mock_litellm.completion.call_args_list[1]
    tool_msg = [m for m in second.kwargs["messages"] if m.get("role") == "tool"][-1]
    return calls, output, tool_msg


class TestThroughTheLoop:
    def test_unknown_keys_only_returns_an_error_naming_valid_params(self):
        calls, output, tool_msg = _run_one_call(SEARCH_SCHEMA, '{"query_string": "x"}')

        assert calls == []  # the tool was not invoked
        assert output.status.is_success()
        content = tool_msg["content"]
        assert content.startswith("Error:")
        assert "query_string" in content
        assert "query" in content and "limit" in content
        assert output.tool_calls[0].result == content

    def test_garbled_key_is_rejected(self):
        # A key with a stray quote/backslash the model produced.
        calls, _, tool_msg = _run_one_call(SEARCH_SCHEMA, '{"query\\"": "x"}')

        assert calls == []
        assert tool_msg["content"].startswith("Error:")

    def test_missing_required_key_returns_an_error(self):
        calls, _, tool_msg = _run_one_call(SEARCH_SCHEMA_REQUIRED, '{"limit": 5}')

        assert calls == []
        content = tool_msg["content"]
        assert content.startswith("Error:")
        assert "missing required" in content
        assert "query" in content

    def test_empty_arguments_with_a_required_key_are_rejected(self):
        calls, _, tool_msg = _run_one_call(SEARCH_SCHEMA_REQUIRED, "{}")

        assert calls == []
        assert "missing required" in tool_msg["content"]

    def test_invalid_json_with_a_required_key_is_rejected(self):
        calls, _, tool_msg = _run_one_call(SEARCH_SCHEMA_REQUIRED, '{"query": ')

        assert calls == []
        assert "missing required" in tool_msg["content"]

    def test_valid_call_with_extra_keys_allowed_by_the_schema_runs(self):
        calls, output, tool_msg = _run_one_call(
            SEARCH_SCHEMA_REQUIRED, '{"query": "x", "verbose": true}'
        )

        assert calls == [{"query": "x", "verbose": True}]
        assert tool_msg["content"] == "found it"
        assert output.status.is_success()

    def test_extra_key_rejected_when_the_schema_forbids_extras(self):
        schema = {**SEARCH_SCHEMA_REQUIRED, "additionalProperties": False}
        calls, _, tool_msg = _run_one_call(schema, '{"query": "x", "verbose": true}')

        assert calls == []
        assert "verbose" in tool_msg["content"]

    def test_empty_arguments_without_required_keys_run(self):
        calls, _, tool_msg = _run_one_call(SEARCH_SCHEMA, "{}")

        assert calls == [{}]
        assert tool_msg["content"] == "found it"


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

    def test_mixed_known_and_unknown_pass_when_extras_are_not_forbidden(self):
        assert check_arguments(SEARCH_SCHEMA, {"query": "x", "extra": 1}) is None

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

    @pytest.mark.parametrize("keyword", ["anyOf", "oneOf", "allOf"])
    def test_unknown_check_skipped_for_composed_schemas(self, keyword):
        schema = {
            **SEARCH_SCHEMA,
            keyword: [{"properties": {"other": {"type": "string"}}}],
        }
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


class TestToolTypes:
    """Every tool type gets the check through ``validate_input``."""

    def test_builtin_tool(self):
        tool = BuiltinTool(
            name="t", description="", input_schema=SEARCH_SCHEMA_REQUIRED
        )
        assert tool.validate_input({"query": "x"}) == (True, None)
        valid, message = tool.validate_input({})
        assert not valid and "query" in message

    def test_custom_tool(self):
        tool = CustomTool(name="t", description="", input_schema=SEARCH_SCHEMA_REQUIRED)
        assert tool.validate_input({"query": "x"}) == (True, None)
        assert tool.validate_input({"q": "x"})[0] is False

    def test_mcp_tool_with_the_default_schema_accepts_anything(self):
        # An MCP server that publishes no inputSchema gets {"type": "object"}.
        tool = McpTool(name="t", description="", input_schema={"type": "object"})
        assert tool.validate_input({"whatever": 1}) == (True, None)

    def test_mcp_tool_with_a_permissive_schema(self):
        # No `required`, no `additionalProperties`: only an all-unknown call
        # is refused.
        tool = McpTool(name="t", description="", input_schema=SEARCH_SCHEMA)
        assert tool.validate_input({"query": "x", "extra": 1}) == (True, None)
        assert tool.validate_input({}) == (True, None)
        assert tool.validate_input({"query_string": "x"})[0] is False

    def test_knowledge_search_tool_default_schema(self):
        tool = KnowledgeSearchTool(name="kb", description="")
        assert tool.validate_input({"query": "x"}) == (True, None)
        valid, message = tool.validate_input({"q": "x"})
        assert not valid and "query" in message

    def test_delegate_tool_default_schema(self):
        tool = DelegateTool(name="d", description="")
        assert tool.validate_input({"task": "x"}) == (True, None)
        assert tool.validate_input({})[0] is False

    def test_a_subclass_override_still_wins(self):
        class Lenient(BuiltinTool):
            def validate_input(self, arguments):
                return True, None

        tool = Lenient(name="t", description="", input_schema=SEARCH_SCHEMA_REQUIRED)
        assert tool.validate_input({}) == (True, None)
