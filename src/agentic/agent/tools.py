"""Tool definitions for agent ReAct loop."""

from __future__ import annotations

import inspect
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from agentic.agent.tool_config import (
    CUSTOM_TOOL_TIMEOUT,
    DEFAULT_MAX_RESULT_CHARS,
    DELEGATE_MAX_STEPS,
    MAX_TOOL_OUTPUT_LENGTH,
    MCP_TOOL_TIMEOUT,
)
from agentic.knowledge.model_config import (
    DEFAULT_MAX_CONTEXT_TOKENS as _DEFAULT_MAX_CONTEXT_TOKENS,
)
from agentic.outbound import REFUSED_URL_MESSAGE, SSRFError, safe_request

if TYPE_CHECKING:
    from agentic.execution.context import ExecutionContext

logger = logging.getLogger(__name__)

# Schema keywords that can make a key valid without it being listed in
# `properties`. With any of them present, unknown keys are not judged.
_EXTRA_KEY_KEYWORDS = (
    "patternProperties",
    "anyOf",
    "oneOf",
    "allOf",
    "$ref",
    "if",
    "dependencies",
    "dependentSchemas",
    "unevaluatedProperties",
)


def argument_check_enabled() -> bool:
    """Whether the agent loop checks tool-call arguments against the tool's
    schema (``check_arguments``). On unless ``AGENT_TOOL_ARGUMENT_CHECK`` is
    ``false``, ``0``, ``off`` or ``no`` (any case); read per call, like the
    loop's other AGENT_* settings."""
    value = os.getenv("AGENT_TOOL_ARGUMENT_CHECK", "true").strip().lower()
    return value not in ("false", "0", "off", "no")


def parameter_names(schema: Any) -> str | None:
    """The parameters a tool's ``schema`` lists, required ones marked, for a
    message to the model; None when it lists none."""
    if not isinstance(schema, dict):
        return None
    properties = schema.get("properties")
    if not isinstance(properties, dict) or not properties:
        return None
    required = schema.get("required")
    required = required if isinstance(required, list) else []
    return ", ".join(
        f"{name} (required)" if name in required else name for name in properties
    )


def check_arguments(schema: Any, arguments: Any) -> str | None:
    """Why ``arguments`` clearly do not fit a tool's JSON ``schema``, or None.

    Conservative on purpose: only calls that cannot be what the tool
    expects are refused. A key in ``required`` that is missing is reported
    (so a schema that lists every key in ``required``, as strict-mode
    schemas do, refuses a call without one of them even when the handler
    would accept it). Unknown keys (not in
    ``properties``) are reported only when none of the provided keys is a
    known property, also under ``additionalProperties: false`` (servers that
    publish it commonly strip unknown keys rather than refuse them), and not
    when the schema allows extras explicitly (``additionalProperties`` true
    or a schema, ``patternProperties``, or a keyword such as ``anyOf``). A
    schema without ``properties`` is checked for ``required`` only, and
    arguments that are not an object are not checked.
    """
    if not isinstance(schema, dict) or not isinstance(arguments, dict):
        return None

    required = schema.get("required")
    required = required if isinstance(required, list) else []
    missing = [k for k in required if isinstance(k, str) and k not in arguments]

    properties = schema.get("properties")
    unknown: list[str] = []
    if isinstance(properties, dict) and properties:
        extras = schema.get("additionalProperties")
        extras_allowed = (
            extras is True
            or isinstance(extras, dict)
            or any(k in schema for k in _EXTRA_KEY_KEYWORDS)
        )
        if not extras_allowed and not any(key in properties for key in arguments):
            unknown = list(arguments)

    if not missing and not unknown:
        return None

    problems = []
    if unknown:
        problems.append("unknown parameter(s) " + ", ".join(map(repr, unknown)))
    if missing:
        problems.append(
            "missing required parameter(s) " + ", ".join(map(repr, missing))
        )
    message = "; ".join(problems) + "."
    names = parameter_names(schema)
    if names:
        message += f" Valid parameters: {names}."
    return message + " Call the tool again with these parameter names."


@dataclass
class ToolDefinition:
    """Base class for all tool types."""

    name: str
    description: str
    input_schema: dict[str, Any]

    # Execution metadata (fail-closed defaults)
    is_concurrency_safe: bool = False  # Safe to run in parallel?
    is_read_only: bool = False  # Does not modify state?
    is_destructive: bool = False  # Irreversible action?
    max_result_chars: int | None = DEFAULT_MAX_RESULT_CHARS  # None = unlimited

    def validate_input(self, arguments: dict[str, Any]) -> tuple[bool, str | None]:
        """Validate input before execution. Override for custom validation.

        The agent loop also checks the arguments against ``input_schema``
        (``check_arguments``), after PreToolUse hooks."""
        return True, None

    def execute(
        self, arguments: dict[str, Any], context: ExecutionContext | None
    ) -> str | list[dict[str, Any]]:
        raise NotImplementedError(f"Tool {self.name} does not implement execute()")

    def to_function_schema(self) -> dict[str, Any]:
        """Convert to OpenAI function-calling format for LiteLLM."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.input_schema,
            },
        }


@dataclass
class BuiltinTool(ToolDefinition):
    """Host-provided tool. Execution logic is in-process."""

    handler: Callable[[dict[str, Any], ExecutionContext | None], str] = field(
        default=None, repr=False
    )

    def execute(
        self, arguments: dict[str, Any], context: ExecutionContext | None
    ) -> str:
        return self.handler(arguments, context)


@dataclass
class CustomTool(ToolDefinition):
    """Client-defined tool. Calls an HTTP endpoint."""

    endpoint: str = ""
    method: str = "POST"
    headers: dict[str, str] = field(default_factory=dict)
    timeout: int = CUSTOM_TOOL_TIMEOUT
    max_output_length: int = MAX_TOOL_OUTPUT_LENGTH

    def execute(
        self, arguments: dict[str, Any], context: ExecutionContext | None
    ) -> str:
        try:
            response = safe_request(
                self.method,
                self.endpoint,
                json=arguments,
                headers=self.headers,
                timeout=self.timeout,
                log_label=f"custom tool {self.name!r}",
            )
        except SSRFError:
            # One message whatever the reason (the reason is in the log), so
            # the model cannot tell an internal name from a typo.
            return f"Error: {REFUSED_URL_MESSAGE}"
        response.raise_for_status()
        return response.text[: self.max_output_length]


@dataclass
class KnowledgeSearchTool(ToolDefinition):
    """Tool that searches knowledge bases via the host's retrieval pipeline.

    The search_handler is injected by the host at execution time
    (it wraps create_and_execute()). The core library doesn't depend on
    Flask/SQLAlchemy — the handler bridges that gap.
    """

    # Override parent's required input_schema with a default so callers can omit it.
    # __post_init__ auto-generates the schema when an empty dict is passed.
    input_schema: dict[str, Any] = field(default_factory=dict)

    # Metadata overrides: knowledge search is safe to parallelise and read-only
    is_concurrency_safe: bool = True
    is_read_only: bool = True
    max_result_chars: int | None = None  # Unlimited

    knowledge_base_configs: list[dict[str, Any]] = field(default_factory=list)
    max_context_tokens: int = _DEFAULT_MAX_CONTEXT_TOKENS
    include_kb_filter: bool = False
    search_handler: Callable[..., str | list[dict[str, Any]]] | None = field(
        default=None, repr=False
    )

    def __post_init__(self):
        # Auto-generate input_schema if not provided (empty dict)
        if not self.input_schema:
            props: dict[str, Any] = {
                "query": {"type": "string", "description": "Search query"},
            }
            required = ["query"]
            if self.include_kb_filter:
                kb_names = [
                    c.get("name", c.get("id", "")) for c in self.knowledge_base_configs
                ]
                props["knowledge_base_names"] = {
                    "type": "array",
                    "items": {"type": "string", "enum": kb_names},
                    "description": "Which knowledge bases to search. Omit to search all.",
                }
            self.input_schema = {
                "type": "object",
                "properties": props,
                "required": required,
            }

    def execute(
        self, arguments: dict[str, Any], context: ExecutionContext | None
    ) -> str | list[dict[str, Any]]:
        if self.search_handler is None:
            raise NotImplementedError(
                f"KnowledgeSearchTool '{self.name}' has no search_handler. "
                "The caller must inject one at execution time."
            )

        kb_configs = self.knowledge_base_configs

        # Filter by requested KB names if provided
        requested_names = arguments.get("knowledge_base_names")
        if requested_names and self.include_kb_filter:
            requested_set = set(requested_names)
            kb_configs = [c for c in kb_configs if c.get("name") in requested_set]
            if not kb_configs:
                return "No matching knowledge bases found for the requested names."

        session_history = context.session_history if context else None
        result = self.search_handler(
            query=arguments["query"],
            kb_configs=kb_configs,
            max_tokens=self.max_context_tokens,
            session_history=session_history,
        )
        # Handler may return (content, metadata) tuple with context_handler_id
        if isinstance(result, tuple) and len(result) == 2:
            content, metadata = result
            if (
                context
                and isinstance(metadata, dict)
                and metadata.get("context_handler_id")
            ):
                context.emit_event(
                    {
                        "type": "context_handler_created",
                        "context_handler_id": metadata["context_handler_id"],
                        "tool_name": self.name,
                        "query": arguments.get("query", ""),
                    }
                )
            return content
        return result


@dataclass
class McpTool(ToolDefinition):
    """Tool backed by an MCP server."""

    input_schema: dict[str, Any] = field(default_factory=dict)
    server_name: str = ""
    server_url: str = ""
    server_headers: dict[str, str] = field(default_factory=dict)
    transport: str = "http"
    mcp_tool_name: str = ""

    def execute(
        self, arguments: dict[str, Any], context: ExecutionContext | None
    ) -> str:
        from agentic.mcp.client import call_mcp_tool

        return call_mcp_tool(
            server_url=self.server_url,
            server_headers=self.server_headers,
            tool_name=self.mcp_tool_name,
            arguments=arguments,
            timeout=MCP_TOOL_TIMEOUT,
        )


# Agent.run() arguments run_options cannot set. A delegation passes input,
# context, tools and max_steps itself. It passes no session: a delegate's
# input is its task alone.
RESERVED_RUN_OPTIONS = frozenset({"input", "session", "context", "tools", "max_steps"})


def validate_run_options(run_options: dict[str, Any] | None, agent: Any = None) -> None:
    """Raise ValueError if ``run_options`` cannot be passed to a delegated
    agent's ``run()``: a reserved key, or one that ``run()`` does not accept.

    The check is against ``agent.run`` (``Agent.run`` when no agent is
    given), so it holds for an agent whose ``run()`` takes more.
    """
    if not run_options:
        return
    reserved = RESERVED_RUN_OPTIONS & set(run_options)
    if reserved:
        raise ValueError(
            f"run_options cannot set {sorted(reserved)}; the delegation sets them"
        )
    run = getattr(agent, "run", None)
    if run is None:
        from agentic.agent.agent import Agent

        run = Agent.run
    try:
        parameters = inspect.signature(run).parameters
    except (TypeError, ValueError):
        return
    if any(p.kind is p.VAR_KEYWORD for p in parameters.values()):
        return
    unknown = set(run_options) - set(parameters)
    if unknown:
        accepted = sorted(set(parameters) - RESERVED_RUN_OPTIONS - {"self"})
        raise ValueError(
            f"run_options cannot set {sorted(unknown, key=str)}: the agent's run() "
            f"does not accept them. It accepts {accepted}; a model setting such as "
            "temperature belongs to the Agent itself"
        )


@dataclass
class DelegateTool(ToolDefinition):
    """Delegates to a sub-agent, running a nested ReAct loop.

    Used by the orchestration supervisor to invoke specialist agents.
    The delegate creates a child ExecutionContext and calls agent.run().
    An optional on_run_complete hook is invoked after the sub-agent returns —
    the host uses this to persist the delegated run.
    """

    # Override parent's input_schema with auto-generated default
    input_schema: dict[str, Any] = field(default_factory=dict)

    # Metadata override: delegate results can be arbitrarily large
    max_result_chars: int | None = None  # Unlimited

    agent: Any = field(
        default=None, repr=False
    )  # Agent instance (Any to avoid circular import)
    agent_tools: dict[str, ToolDefinition] = field(default_factory=dict)
    max_steps: int = DELEGATE_MAX_STEPS
    on_run_complete: Callable[[dict[str, Any]], None] | None = field(
        default=None, repr=False
    )
    # Opaque host identifier for the delegated agent — propagated into
    # the on_run_complete payload so the host can persist
    # delegated runs with their right agent_id. None when the caller
    # didn't register one (delegations from non-host code).
    agent_id: str | None = None
    # Keyword arguments for the delegated agent's run(), such as its
    # fallback_model or timeout_seconds, so a delegated agent runs with the
    # settings it has when it runs on its own. The keys in
    # RESERVED_RUN_OPTIONS (input, session, context, tools, max_steps) and
    # keys run() does not accept raise ValueError. The tool keeps a copy.
    # A timeout_seconds ends this delegation only, not the run that delegates.
    run_options: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.run_options = dict(self.run_options or {})
        validate_run_options(self.run_options, self.agent)
        if not self.input_schema:
            self.input_schema = {
                "type": "object",
                "properties": {
                    "task": {
                        "type": "string",
                        "description": "What you need this agent to do",
                    },
                },
                "required": ["task"],
            }

    def execute(
        self, arguments: dict[str, Any], context: ExecutionContext | None
    ) -> str:
        if context is None:
            from agentic.execution.context import ExecutionContext as EC

            context = EC()

        agent_name = self.agent.name if self.agent else self.name
        # Create child context (raises MaxDepthExceeded if at limit). With a
        # timeout the delegate's run sets its context's abort signal when the
        # time is up, so it gets its own: the shared one would abort this run
        # and every other delegate with it.
        child_ctx = context.child_context(
            agent_name=agent_name,
            agent_id=self.agent_id,
            own_abort_signal=bool(self.run_options.get("timeout_seconds")),
        )

        context.emit_event(
            {
                "type": "delegation_started",
                # The parent emits this, so the stamped agent_name/agent_id
                # are the parent's; the delegate is "agent"/"child_agent_id".
                "agent": agent_name,
                "child_agent_id": self.agent_id,
                "task": arguments.get("task", ""),
                "child_execution_id": child_ctx.execution_id,
            }
        )

        output = self.agent.run(
            input=arguments["task"],
            context=child_ctx,
            tools=self.agent_tools if self.agent_tools else None,
            max_steps=self.max_steps,
            **self.run_options,
        )

        context.emit_event(
            {
                "type": "delegation_completed",
                "agent": agent_name,
                "child_agent_id": self.agent_id,
                "child_execution_id": child_ctx.execution_id,
                "status": output.status.value,
                "steps": output.steps,
                "usage": output.usage,
            }
        )

        if self.on_run_complete is not None:
            try:
                self.on_run_complete(
                    {
                        "agent_name": agent_name,
                        "agent_id": self.agent_id,
                        "model": self.agent.model if self.agent else None,
                        "child_execution_id": child_ctx.execution_id,
                        "orchestration_run_id": context.orchestration_run_id,
                        "task": arguments.get("task", ""),
                        "content": output.content,
                        "status": output.status,
                        "error": output.error,
                        "usage": output.usage or {},
                        "steps": output.steps,
                        "events": output.events,
                        "tool_calls": [
                            tc.to_dict() for tc in (output.tool_calls or [])
                        ],
                        "messages": output.messages or [],
                        "started_at": output.started_at,
                        "completed_at": output.completed_at,
                    }
                )
            except Exception:
                logger.exception(
                    "DelegateTool.on_run_complete hook failed for %s; continuing",
                    agent_name,
                )

        return output.content or output.error or ""
