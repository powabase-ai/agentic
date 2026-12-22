"""
Agent - single LLM-powered agent definition and execution.
"""

import contextvars
import json
import logging
import os
import queue
import threading
import time
from collections.abc import AsyncGenerator, Callable, Generator
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any

import litellm

from agentic.agent.cache import add_cache_breakpoints, sort_tools_for_cache
from agentic.agent.compaction import (
    CONTINUATION_NUDGE,
    UsageAnchor,
    compact_messages,
    compaction_output_reserve,
    estimate_token_count,
    get_context_threshold,
    image_count,
    inline_image_bytes,
    limit_inline_image_bytes,
    max_inline_image_bytes,
    prune_messages,
    request_byte_room,
    thinking_budget,
    truncate_messages,
    usage_anchor,
)
from agentic.agent.errors import (
    classify_error,
    classify_finish_reason,
    is_request_too_large,
    is_too_many_images,
)
from agentic.agent.loop_state import LoopState
from agentic.agent.message import drop_reasoning_replay_fields, reasoning_replay_fields
from agentic.agent.normalization import normalize_messages
from agentic.agent.output import AgentOutput, ToolCallRecord
from agentic.agent.session import AgentSession
from agentic.agent.tools import (
    ToolDefinition,
    argument_check_enabled,
    check_arguments,
    parameter_names,
)
from agentic.execution.context import ExecutionContext
from agentic.execution.status import ExecutionStatus
from agentic.knowledge.model_config import AGENT_DEFAULT_MODEL
from agentic.llm.answer_markup import StreamingAnswerFilter, clean_final_answer
from agentic.llm.provider_keys import (
    is_caller_key_rejection,
    redact,
    refuses_uncovered_fallback,
    scope_iterator,
    scoped_key_for_model,
)
from agentic.llm.reasoning_extractor import extract_reasoning_artifact
from agentic.llm.retired_models import resolve as resolve_retired
from agentic.llm.routing import (
    accepts_tool_choice_none,
    api_key_kwargs,
    loop_reasoning_call_kwargs,
    maybe_route_through_responses,
    reasoning_call_kwargs,
    sampling_call_kwargs,
    supports_parallel_tool_calls,
)

logger = logging.getLogger(__name__)

# litellm's `request_timeout` default is 6000.0s, so a provider that accepts a
# call and never answers holds the run for 100 minutes: `timeout_seconds` and a
# client abort both set `abort_signal`, which is only read between stream
# chunks and so cannot end a call still waiting for its first one. On a
# streaming call the timeout bounds each read (time to first byte, then the
# gap between chunks), not the whole generation. A non-streaming call sends
# nothing until the answer is complete, so there the same bound would cap the
# whole generation; those calls keep litellm's default.
#
# It is per ATTEMPT: with `num_retries: 3` plus the provider SDK's own retries,
# a provider that never answers costs up to ~7x this before the run fails. The
# retries are also the recovery path — an intermittently stuck upstream usually
# answers the next request — so the bound is kept short enough for a retry to
# happen within minutes, and long enough to clear a slow first token on a large
# context.
_DEFAULT_LLM_TIMEOUT_SECONDS = 300.0


def _llm_timeout_kwargs(*, stream: bool) -> dict[str, float]:
    """``{"timeout": s}`` for a streaming agent model call; ``{}`` otherwise.

    Read per call, not at import, so ``monkeypatch.setenv`` works in tests
    (same as ``AGENT_LLM_STREAMING_ENABLED``). ``AGENT_LLM_TIMEOUT_SECONDS`` of
    0 or less leaves the call to litellm's own default; a value that is not a
    number is logged and ignored, so a bad setting cannot fail every run.
    """
    if not stream:
        return {}
    raw = os.getenv("AGENT_LLM_TIMEOUT_SECONDS")
    seconds = _DEFAULT_LLM_TIMEOUT_SECONDS
    if raw is not None:
        try:
            seconds = float(raw)
        except ValueError:
            logger.warning(
                "Invalid AGENT_LLM_TIMEOUT_SECONDS=%r (not a number); using %ss",
                raw,
                _DEFAULT_LLM_TIMEOUT_SECONDS,
            )
    return {"timeout": seconds} if seconds > 0 else {}


def _usage_stub(usage: dict[str, int]):
    """Wrap a usage dict so it satisfies extract_reasoning_artifact's
    attribute-access (`.completion_tokens`, `.completion_tokens_details.reasoning_tokens`,
    `.thoughts_token_count`). The streaming path returns usage as a flat dict;
    reasoning_extractor expects the litellm response object's nested shape."""
    from types import SimpleNamespace

    completion_details = SimpleNamespace(
        reasoning_tokens=usage.get("reasoning_tokens"),
    )
    prompt_details = SimpleNamespace(
        cached_tokens=usage.get("cached_tokens"),
    )
    return SimpleNamespace(
        usage=SimpleNamespace(
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            total_tokens=usage.get("total_tokens"),
            completion_tokens_details=completion_details,
            prompt_tokens_details=prompt_details,
            thoughts_token_count=usage.get("reasoning_tokens"),
        ),
        id=None,
    )


def _emit_hook_executions(context, result) -> None:
    """Emit one `hook_result` event per hook execution (observability)."""
    if context is None or not getattr(result, "executions", None):
        return
    for ex in result.executions:
        # NB: the hook's lifecycle event goes under `hook_event`, NOT `event` —
        # the SSE drain builds frames as {"event": <type>, **event}, so an inner
        # `event` key would clobber the envelope and mislabel `hook_result`
        # frames on the wire.
        context.emit_event(
            {
                "type": "hook_result",
                "hook_id": ex.hook_id,
                "position": ex.position,
                "hook_event": ex.event,
                "status": ex.status,
                "modified": ex.modified,
                "blocked": ex.blocked,
                "latency_ms": ex.latency_ms,
                "message": ex.message,
            }
        )


# The image count above which the Claude API applies its stricter per-image
# dimension limit to every image of a request; at or under it the limit does
# not apply (https://platform.claude.com/docs/en/build-with-claude/vision).
# After a refusal that names that limit the loop caps a request's images here.
_MANY_IMAGE_THRESHOLD = 20

# Lead text of the user message that carries a tool result's images (see
# `_build_tool_message`). Such a message is the loop's, not the user's request.
_RETRIEVED_IMAGES_TEXT = "Here are the retrieved images from the knowledge base search:"


def _is_retrieved_images_message(message: dict[str, Any]) -> bool:
    content = message.get("content")
    return (
        isinstance(content, list)
        and bool(content)
        and isinstance(content[0], dict)
        and content[0].get("text") == _RETRIEVED_IMAGES_TEXT
    )


def _is_compaction_message(messages: list[Any], i: int) -> bool:
    """Whether ``messages[i]`` is one of the two user messages a compaction
    leaves behind: the continuation nudge, or the summary right before it
    (see ``compact_messages``). Neither carries a marker, so they are told by
    the nudge's text and by position."""

    def is_nudge(j: int) -> bool:
        return (
            j < len(messages)
            and isinstance(messages[j], dict)
            and messages[j].get("role") == "user"
            and messages[j].get("content") == CONTINUATION_NUDGE
        )

    return is_nudge(i) or is_nudge(i + 1)


def _run_request(input: str | list[dict[str, Any]]) -> dict[str, Any] | None:
    """The user message that started this run: the request every compaction
    and truncation must carry through verbatim.

    For a string input it is the message ``_build_messages`` makes of it. For
    a list input (a caller chaining one run's messages into the next) it is
    the last user message of that list that the loop did not write itself:
    not a message carrying a tool result's images, not an injected message,
    and not the summary or the continuation nudge of an earlier compaction.
    Session history is never the run's request.
    """
    if isinstance(input, str):
        return {"role": "user", "content": input}
    if isinstance(input, list):
        for i in range(len(input) - 1, -1, -1):
            message = input[i]
            if (
                isinstance(message, dict)
                and message.get("role") == "user"
                and not message.get("_injected")
                and not _is_retrieved_images_message(message)
                and not _is_compaction_message(input, i)
            ):
                return message
    return None


def _image_marker(n: int) -> str:
    """Where the ``n``-th image (1-based, per tool call) of a tool result was."""
    return f"[image {n}]"


def _build_tool_message(
    tc_id: str, result, tool_name: str | None = None
) -> tuple[dict, dict | None]:
    """Build a tool result message, handling multimodal content.

    LLM APIs require role: "tool" content to be a string. When tool results
    contain multimodal content (list[dict] with image_url blocks), we split
    them: text goes in the tool message, images are returned as a separate
    user message to be appended *after* all tool messages (APIs require all
    tool responses to be consecutive).

    Each image keeps its place by a numbered marker (``[image n]``, counted
    per call). The tool message holds every text part, in order, with the
    marker where the image was: on the same line when the text right before
    it is a label, ending in ":" (``PDF page 3: [image 1]``), else on its own
    line, so a sentence is never read as naming the image. The user
    message holds only fixed text this function writes: the lead line, a line
    naming the call (``tc_id``, as the tool message's ``tool_call_id``, and
    ``tool_name``), and the marker directly before each image. No text the
    tool returned goes in the user message: it may come from a document, and
    there it would read as the user's own words.

    Returns (tool_message, optional_user_message).
    """
    if isinstance(result, list):
        lines: list[str] = []
        image_blocks: list[dict] = []
        images = 0
        after_text = False
        for item in result:
            if not isinstance(item, dict):
                after_text = False
                continue
            if item.get("type") == "text":
                lines.append(item.get("text", ""))
                after_text = True
            elif item.get("type") == "image_url":
                images += 1
                marker = _image_marker(images)
                image_blocks += [{"type": "text", "text": marker}, item]
                if after_text and lines[-1].rstrip(" \t").endswith(":"):
                    lines[-1] = f"{lines[-1]} {marker}"
                else:
                    lines.append(marker)
                after_text = False
            else:
                after_text = False
        tool_msg = {
            "role": "tool",
            "tool_call_id": tc_id,
            "content": "\n".join(lines) if lines else "[Retrieved multimodal content]",
        }
        if image_blocks:
            call = f"{tc_id} ({tool_name})" if tool_name else tc_id
            user_msg = {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": _RETRIEVED_IMAGES_TEXT,
                    },
                    {"type": "text", "text": f"Images from tool call {call}:"},
                    *image_blocks,
                ],
            }
            return tool_msg, user_msg
        return tool_msg, None
    else:
        return {
            "role": "tool",
            "tool_call_id": tc_id,
            "content": result,
        }, None


def _repeated_call_notice(tool_name: str, final: bool) -> str:
    """What the repeated-call guard tells the model, on the repeated call's
    result."""
    notice = (
        f"[Notice: you have called `{tool_name}` 3 times in a row with "
        "identical arguments. Repeating the same call will not change the "
        "result. "
    )
    if final:
        return notice + (
            "This happened twice, so tool use is disabled for the rest of this "
            "response: answer the request with the information you already "
            "have.]"
        )
    return notice + (
        "Change the arguments (check the tool's parameter names), try a "
        "different approach, or answer with the information you already have.]"
    )


def _with_repeated_call_notice(
    messages: list[dict[str, Any]], call_id: str, notice: str
) -> list[dict[str, Any]]:
    """``messages`` with ``notice`` appended to the result of tool call
    ``call_id``: the newest such result, as a provider may reuse ids across
    steps. The guard runs right after the call, so its result is there."""
    for i in range(len(messages) - 1, -1, -1):
        message = messages[i]
        if message.get("role") == "tool" and message.get("tool_call_id") == call_id:
            content = message.get("content")
            text = f"{content}\n\n{notice}" if content else notice
            return messages[:i] + [{**message, "content": text}] + messages[i + 1 :]
    return messages


def _provider_of(model: str) -> str | None:
    """The LiteLLM provider ``model`` routes to, or None when it cannot tell."""
    try:
        return litellm.get_llm_provider(model)[1]
    except Exception:
        return None


def _reasoning_source(model: str) -> str | None:
    """Who produced a model's reasoning, for the fallback guard: the LiteLLM
    provider, or for OpenRouter the provider plus the model's vendor
    (``openrouter/<vendor>``), since one OpenRouter key reaches many vendors'
    models. It sees only the model a request names: a vendor switch OpenRouter
    makes itself (``openrouter/auto``, its own fallbacks) is invisible here."""
    provider = _provider_of(model)
    if provider == "openrouter":
        parts = model.split("/")
        if len(parts) >= 3 and parts[0] == "openrouter":
            return f"openrouter/{parts[1]}"
    return provider


def _on_anthropic_route(model: str) -> bool:
    """Whether ``model`` is Claude whose replayed thinking can carry
    signatures: direct, or through OpenRouter."""
    return _reasoning_source(model) in ("anthropic", "openrouter/anthropic")


def _is_bound_detail(detail: Any) -> bool:
    """An OpenRouter reasoning detail that can be bound to its prefix: signed,
    or encrypted. Plain reasoning text is not."""
    return isinstance(detail, dict) and bool(
        detail.get("signature") or detail.get("type") == "reasoning.encrypted"
    )


def _without_bound_reasoning(message: dict[str, Any]) -> dict[str, Any]:
    """``message`` without thinking blocks and without bound reasoning details."""
    out = {k: v for k, v in message.items() if k != "thinking_blocks"}
    details = out.get("reasoning_details")
    if details:
        kept = [d for d in details if not _is_bound_detail(d)]
        if kept:
            out["reasoning_details"] = kept
        else:
            del out["reasoning_details"]
    return out


def _provider_view(message: dict[str, Any]) -> tuple[Any, ...]:
    return (
        message.get("role"),
        message.get("content"),
        message.get("tool_calls"),
        message.get("tool_call_id"),
    )


def _without_blocks_after_edit(
    before: list[dict[str, Any]], after: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Drop Claude thinking blocks, and signed or encrypted OpenRouter
    reasoning details, from every assistant message at or after the first
    message an edit changed.

    A thinking block's signature binds everything before it, so a block that
    follows a rewritten message is rejected; blocks before the edit stay valid
    (and keep thinking on). Messages are compared on what the provider sees —
    role, content, tool calls, tool-call id — so bookkeeping keys and message
    removals both count conservatively.
    """
    edit_at = len(after)
    for i, message in enumerate(after):
        if i >= len(before) or _provider_view(before[i]) != _provider_view(message):
            edit_at = i
            break
    return [
        _without_bound_reasoning(m)
        if i >= edit_at
        and m.get("role") == "assistant"
        and ("thinking_blocks" in m or "reasoning_details" in m)
        else m
        for i, m in enumerate(after)
    ]


def _report_answer_withheld(
    context: ExecutionContext, model: str, step: int, content_chars: int
) -> None:
    """Log (without the text) and emit ``final_answer_withheld``: the final
    answer held tool-call markup, so the run completes without content."""
    logger.warning(
        "final_answer_withheld",
        extra={
            "model": model,
            "step": step,
            "reason": "tool_call_markup",
            "content_chars": content_chars,
        },
    )
    context.emit_event(
        {
            "type": "final_answer_withheld",
            "step": step,
            "reason": "tool_call_markup",
        }
    )


def _final_answer(
    content: Any, context: ExecutionContext, model: str, step: int
) -> Any:
    """``content`` under the final-answer rule (``clean_final_answer``):
    trailing end-of-turn tokens stripped; None, reported as withheld, when
    it holds tool-call markup. Anything but a string is returned as it is."""
    if not isinstance(content, str):
        return content
    cleaned = clean_final_answer(content)
    if cleaned is None:
        _report_answer_withheld(context, model, step, len(content))
    return cleaned


def _within_image_budget(
    messages: list[dict[str, Any]],
    task_message: dict[str, Any] | None,
    max_bytes: int | None = None,
    max_images: int | None = None,
    model: str | None = None,
    tools: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """``messages`` with the oldest images replaced until the request fits the
    inline image byte budget and the image cap (see
    ``limit_inline_image_bytes``). ``max_bytes`` and ``max_images`` are the
    run's own tighter limits, set after a provider refused a request; None
    means the configured ones. For a ``model`` whose provider limits the
    request body (``request_byte_room``), the byte budget is also held
    within what that limit leaves for images next to the rest of the
    request, ``tools`` included.

    The provider's limit and the run's ``max_bytes`` are limits the provider
    enforces (one known in advance, one learned from its refusal), so they
    are passed on as ``hard_max_bytes``: the images the model has just
    retrieved are removed too when they alone are over one. Kept, they make
    a request the provider can never accept, and the run fails on it. The
    configured budget (``AGENT_MAX_INLINE_IMAGE_BYTES``) stays a soft one.

    Replacing an image rewrites an earlier message, so thinking blocks after
    it would be rejected on replay; they are dropped the way pruning drops
    them. The same list object comes back when nothing had to change.
    """
    room = request_byte_room(model, messages, tools) if model is not None else None
    hard = [limit for limit in (room, max_bytes) if limit is not None and limit > 0]
    if room is not None:
        configured = max_inline_image_bytes()
        budget = min(room, configured) if configured > 0 else room
        max_bytes = (
            budget if max_bytes is None or max_bytes <= 0 else min(max_bytes, budget)
        )
    limited = limit_inline_image_bytes(
        messages,
        max_bytes,
        task_message=task_message,
        max_images=max_images,
        hard_max_bytes=min(hard) if hard else None,
    )
    if limited is messages:
        return messages
    return _without_blocks_after_edit(messages, limited)


def _context_tokens(
    messages: list[dict[str, Any]], anchor: UsageAnchor | None, model: str
) -> int:
    """The context size a threshold decision uses: anchored to the provider's
    last reported usage when ``anchor`` describes ``messages``, the heuristic
    estimate otherwise (see ``compaction.anchored_token_count``, which this
    mirrors through this module's ``estimate_token_count``)."""
    counted = (
        anchor.token_count(messages, model, estimate_token_count)
        if anchor is not None
        else None
    )
    return estimate_token_count(messages) if counted is None else counted


def _without_thinking_blocks(messages: Any) -> list[dict[str, Any]]:
    return [
        {
            k: v
            for k, v in m.items()
            if k not in ("thinking_blocks", "reasoning_details")
        }
        if m.get("role") == "assistant"
        else m
        for m in messages
    ]


class Agent:
    """
    A single LLM-powered agent.

    An Agent wraps an LLM with a system prompt and provides a simple interface
    for running conversations. It can run standalone or be composed into an
    Orchestration or Workflow.

    Attributes:
        model: The LLM model identifier (e.g., "gpt-4o", "claude-3-opus")
        system_prompt: Instructions that define the agent's behavior
        name: Optional name for this agent (useful for logging/debugging)

    Example:
        >>> agent = Agent(
        ...     model="gpt-4o-mini",
        ...     system_prompt="You are a helpful assistant.",
        ...     name="assistant",
        ... )
        >>> output = agent.run("What is 2+2?")
        >>> print(output.content)
        "2 + 2 equals 4."

    See Also:
        - AgentOutput: The result type returned by run()
        - AgentSession: For maintaining conversation history across runs
    """

    def __init__(
        self,
        model: str = AGENT_DEFAULT_MODEL,
        system_prompt: str = "",
        name: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        api_key: str | None = None,
        reasoning_effort: str | None = None,
        parallel_tool_calls: bool | None = None,
    ) -> None:
        """
        Initialize an Agent.

        Args:
            model: LLM model identifier. Supports any model supported by litellm
                   (OpenAI, Anthropic, etc.). Default: "gpt-4o-mini"
            system_prompt: Instructions that define the agent's behavior.
                          This is sent as the system message to the LLM.
            name: Optional name for this agent. Useful for logging and
                  debugging, especially in multi-agent scenarios.
            temperature: Sampling temperature (0-2). None uses the model default.
            max_tokens: Maximum tokens to generate. None uses the model default.
            api_key: Optional API key for the model's provider. Passed directly
                     to litellm, overriding env vars. Enables thread-safe
                     concurrent requests without os.environ mutation. It is
                     never sent to another provider: a run with this key does
                     not fall back to a ``fallback_model`` of another provider,
                     unless the run's ``provider_keys_scope`` has a key for
                     that provider. A key that scope has for this model's
                     provider replaces ``api_key`` on every call
                     (``agentic.llm.provider_keys``).
            reasoning_effort: Optional reasoning effort hint (e.g. "low",
                     "medium", "high") forwarded to reasoning-capable models
                     via litellm. At construction time, this is checked
                     against ``litellm.supports_reasoning`` for ``model``;
                     if the model does not support reasoning, the value is
                     silently dropped and a structured-log breadcrumb
                     ``reasoning_effort_dropped`` is emitted. The resolved
                     value is cached per model and lazily populated for
                     fallback models on first use.
            parallel_tool_calls: Whether the model may call several tools in
                     one step. Sent as ``parallel_tool_calls`` on every
                     ReAct step that offers the model tools it may call;
                     None (the default) sends nothing, which leaves the
                     provider's default (parallel calls allowed). Not sent,
                     with a warning ``parallel_tool_calls_not_sent`` logged
                     once per model: to a model litellm does not list the
                     parameter for (the OpenAI o-series, also on Azure, Ollama, Cohere; see
                     ``agentic.llm.routing.supports_parallel_tool_calls``),
                     and on a run with ``response_format``. litellm drops it
                     for Gemini and Bedrock, so it has no effect there.
        """
        self.model = model
        self.system_prompt = system_prompt
        self.name = name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.api_key = api_key
        if parallel_tool_calls is not None and not isinstance(
            parallel_tool_calls, bool
        ):
            raise TypeError(
                "parallel_tool_calls must be True, False or None, not "
                f"{type(parallel_tool_calls).__name__}"
            )
        self.parallel_tool_calls = parallel_tool_calls
        self._parallel_tool_calls_logged: set[tuple[str, str]] = set()
        self._requested_effort = reasoning_effort
        self._effort_cache: dict[str, str | None] = {}
        self._effort_cache[model] = self._resolve_effort_for_model(model)

    def _resolve_effort_for_model(self, model: str) -> str | None:
        """Construct-time precheck. Drops the param for unsupported models with breadcrumb."""
        if self._requested_effort is None:
            return None
        try:
            # A retired model name answers as its replacement.
            supports = litellm.supports_reasoning(model=resolve_retired(model))
        except Exception:
            supports = False
        if supports:
            return self._requested_effort
        logger.info(
            "reasoning_effort_dropped",
            extra={
                "model": model,
                "requested_effort": self._requested_effort,
                "reason": "model_does_not_support_reasoning",
            },
        )
        return None

    def _resolved_effort_for(self, model: str) -> str | None:
        """Per-call lookup. Caches per model; populates on first use of a fallback."""
        if model not in self._effort_cache:
            self._effort_cache[model] = self._resolve_effort_for_model(model)
        return self._effort_cache[model]

    def _parallel_tool_calls_skip_reason(
        self, routed_model: str, response_format: Any
    ) -> str | None:
        """Why this agent's ``parallel_tool_calls`` is not sent on a request
        to ``routed_model``, or None when it is.

        Not with ``response_format``: litellm implements that on some Claude
        models as a forced json_tool_call, and the parameter would replace
        that tool_choice, so the format would no longer be forced. Not to a
        model litellm does not list it for (``supports_parallel_tool_calls``),
        which it would refuse before sending anything."""
        if response_format is not None:
            return "response_format"
        if not supports_parallel_tool_calls(routed_model):
            return "unsupported_by_model"
        return None

    def _log_parallel_tool_calls_skipped(self, model: str, reason: str) -> None:
        """Log, once per agent, model and reason, that the setting was not
        sent."""
        if (model, reason) in self._parallel_tool_calls_logged:
            return
        self._parallel_tool_calls_logged.add((model, reason))
        logger.warning(
            "parallel_tool_calls_not_sent",
            extra={
                "model": model,
                "reason": reason,
                "parallel_tool_calls": self.parallel_tool_calls,
            },
        )

    def _compaction_model_for(self, model: str) -> str:
        """The model string to send a compaction call under.

        Must match the routing the *real* call applies (see the
        ``maybe_route_through_responses`` call in the ReAct loop), because the
        prompt cache is keyed per API surface: on an OpenAI reasoning model the
        real call goes out as ``openai/responses/<model>`` while a raw
        ``<model>`` goes to chat/completions. Sending the compaction call under
        the unrouted name puts it in a different cache pool, so it is fully
        cache-cold — which would defeat the sole reason compaction is fed the
        un-pruned (larger, costlier) history.
        """
        return maybe_route_through_responses(model, self._resolved_effort_for(model))

    def _compaction_reasoning_kwargs(self, model: str) -> dict[str, Any]:
        """The reasoning kwargs the real call sends for ``model``, for its
        compaction call. Claude keys its cached prefix on thinking and effort,
        so a compaction under other settings could never read what the loop
        cached."""
        return loop_reasoning_call_kwargs(
            self._resolved_effort_for(model), self._compaction_model_for(model)
        )

    def _threshold_for(self, model: str) -> int:
        """The loop's compaction threshold for ``model``. With reasoning on it
        reserves the compaction call's reasoning budget, including a
        budget-based Claude model's thinking budget (see
        ``compaction_output_reserve``)."""
        return get_context_threshold(
            model,
            compaction_output_reserve(
                self.max_tokens,
                self._resolved_effort_for(model) is not None,
                thinking_budget(
                    self._compaction_model_for(model),
                    self._compaction_reasoning_kwargs(model),
                ),
            ),
        )

    @staticmethod
    def _scope_covers(model: str) -> bool:
        """Whether the open provider_keys_scope has a key for ``model``."""
        try:
            return scoped_key_for_model(model) is not None
        except Exception:
            return False

    def _may_fall_back_to(self, fallback_model: str) -> bool:
        """Whether the run may move onto ``fallback_model``: False when the
        agent has an explicit ``api_key`` and ``fallback_model`` is another
        provider's, since that key is for the agent's own model and would be
        sent to the other provider. Logged when False. A model litellm cannot
        resolve does not count as another provider. A fallback whose provider
        the run's ``provider_keys_scope`` covers is allowed: it is sent with
        the scope's key, not with ``api_key``. A scope opened with
        ``refuse_uncovered_fallback`` refuses a fallback it does not cover
        when it covers the agent's own model."""
        if refuses_uncovered_fallback() and self._scope_covers(self.model):
            if not self._scope_covers(fallback_model):
                logger.warning(
                    "model_fallback_skipped",
                    extra={
                        "model": self.model,
                        "fallback_model": fallback_model,
                        "reason": "fallback_provider_not_in_provider_keys_scope",
                    },
                )
                return False
        if self.api_key is None:
            return True
        if self._scope_covers(fallback_model):
            return True
        own = _provider_of(self.model.replace("/responses/", "/", 1))
        other = _provider_of(fallback_model.replace("/responses/", "/", 1))
        if own is None or other is None or own == other:
            return True
        logger.warning(
            "model_fallback_skipped",
            extra={
                "model": self.model,
                "fallback_model": fallback_model,
                "reason": "api_key_is_for_another_provider",
            },
        )
        return False

    def _fall_back(
        self,
        state: LoopState,
        fallback_model: str,
        step: int,
        context: ExecutionContext,
    ) -> LoopState:
        """Move the run onto ``fallback_model``.

        Reasoning replayed to a different provider is at best unreadable and at
        worst turned into malformed input — LiteLLM converts Claude thinking
        blocks into Gemini thought parts — so on a provider change every
        assistant message loses its replay fields, session history included.
        The ``reasoning`` record stays. The same provider, or a model LiteLLM
        cannot resolve, keeps everything: the rule the host applies to session
        history. On OpenRouter, a model from another vendor counts as another
        provider.
        """
        from_provider = _reasoning_source(state.current_model)
        to_provider = _reasoning_source(fallback_model)
        state = state.with_fallback_model(fallback_model)
        if from_provider is None or to_provider is None or from_provider == to_provider:
            return state
        messages = [
            drop_reasoning_replay_fields(m) if m.get("role") == "assistant" else m
            for m in state.messages
        ]
        if messages == list(state.messages):
            return state
        context.emit_event(
            {
                "type": "reasoning_dropped_at_provider_switch",
                "step": step,
                "from_provider": from_provider,
                "to_provider": to_provider,
            }
        )
        return state.recover(messages=messages, reason="model_fallback")

    def run(
        self,
        input: str | list[dict[str, Any]],
        session: AgentSession | None = None,
        context: ExecutionContext | None = None,
        tools: dict[str, ToolDefinition] | None = None,
        max_steps: int = 25,
        fallback_model: str | None = None,
        tool_rules: dict[str, list[dict]] | None = None,
        hooks: list | None = None,
        response_format: dict | None = None,
        timeout_seconds: int | float | None = None,
    ) -> AgentOutput:
        """
        Execute the agent with the given input using a ReAct loop.

        When tools are provided, the agent enters a ReAct (Reason + Act) loop:
        the LLM can request tool calls, receive results, and iterate until it
        produces a final text response or hits the max step limit.

        Without tools, behaves identically to a single LLM call (backward compat).

        The loop is structured as a 5-phase pipeline per iteration:
          Phase 1 (Setup) — abort check, normalize messages, emit step_started
          Phase 2 (LLM Call) — call litellm, accumulate usage, enforce budget
          Phase 3 (Decision) — stop if no tool calls or last step
          Phase 4 (Tool Execution) — execute tools, record results
          Phase 5 (Continuation) — repeated-call guard, compaction, advance state

        Args:
            input: The user input. Can be a string or a list of message dicts
                   in OpenAI format [{"role": "user", "content": "..."}]
            session: Optional session for multi-turn conversations. If provided,
                     previous messages from the session will be included.
            context: Optional execution context. If not provided, a new one
                     will be created with a generated execution_id.
            tools: Optional dict of tool name -> ToolDefinition for the agent
                   to use during execution.
            max_steps: Maximum number of LLM calls before forcing a text-only
                       response. Default: 25.

        Returns:
            AgentOutput containing the response and execution metadata.

        Example:
            >>> output = agent.run("Hello!")
            >>> print(output.content)
            "Hello! How can I help you today?"

            >>> # With tools
            >>> from agentic.agent.tools import BuiltinTool
            >>> tool = BuiltinTool(name="get_time", ...)
            >>> output = agent.run("What time?", tools={"get_time": tool})
        """
        # Create execution context if not provided
        if context is None:
            context = ExecutionContext(
                session_id=session.session_id if session else None,
            )

        started_at = datetime.now()

        # Hard timeout — fire abort_signal after timeout_seconds
        timer: threading.Timer | None = None
        if timeout_seconds:
            if not context.abort_signal:
                context.abort_signal = threading.Event()
            timer = threading.Timer(timeout_seconds, context.abort_signal.set)
            timer.daemon = True
            timer.start()

        # Reasoning surface for AgentOutput: last_artifact tracks the most
        # recent step's extracted artifact; reasoning_was_requested is fixed
        # at run start based on resolved effort for the model. Defined before
        # the try block so all return paths (including OnRunStart-blocked and
        # the bare-except fallback) can reference them safely.
        last_artifact = None
        reasoning_was_requested = self._resolved_effort_for(self.model) is not None

        try:
            collected_events: list[dict] = []

            # Wrap on_event to also collect into local list
            original_on_event = context.on_event

            def collecting_on_event(event: dict) -> None:
                collected_events.append(event)
                if original_on_event:
                    original_on_event(event)

            context.on_event = collecting_on_event

            # OnRunStart hook — fire before anything else
            if hooks:
                from agentic.agent.hooks import run_hooks as _run_hooks

                input_str = input if isinstance(input, str) else str(input)
                on_start = _run_hooks(
                    "OnRunStart",
                    "",
                    {"message": input_str},
                    None,
                    hooks,
                    context=context,
                )
                _emit_hook_executions(context, on_start)
                if on_start.blocked:
                    return AgentOutput(
                        execution_id=context.execution_id,
                        status=ExecutionStatus.FAILED,
                        started_at=started_at,
                        completed_at=datetime.now(),
                        error=on_start.message or "Blocked by OnRunStart hook",
                        events=list(collected_events),
                        reasoning_artifact=last_artifact,
                        reasoning_requested=reasoning_was_requested,
                    )

            # Build messages list
            messages = self._build_messages(input, session)
            # Pinned through every compaction and truncation below, so the
            # model never works on without the question it was asked.
            task_message = _run_request(input)

            # Build tool schemas using cache-aware ordering
            tool_schemas = None
            available_tool_names = None
            if tools:
                sorted_tools = sort_tools_for_cache(tools)
                tool_schemas = [t.to_function_schema() for t in sorted_tools]
                available_tool_names = set(tools.keys())

            # Initialize structured loop state
            state = LoopState.initial(messages=messages, model=self.model)

            # Accumulator state (not part of LoopState since these only grow)
            all_tool_calls: list[ToolCallRecord] = []
            # Track reasoning_tokens / cached_tokens too — reasoning models
            # report them and the host aggregates the full breakdown.
            # Limiting this dict to the standard 3 keys silently drops
            # reasoning info from multi-step ReAct loops.
            # cache_creation_tokens: prompt-cache writes, which providers with
            # explicit breakpoints bill above the normal input rate.
            total_usage: dict[str, int] = {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "reasoning_tokens": 0,
                "cached_tokens": 0,
                "cache_creation_tokens": 0,
                "total_tokens": 0,
            }
            # Repeated-call guard: (tool_name, arguments_str, call_id) of the
            # calls run, the detections so far, and whether the guard has made
            # the next step the final answer step.
            recent_calls: list[tuple[str, str, str]] = []
            doom_loop_detections = 0
            doom_loop_final_step = False
            # One free retry per run when the provider rejects a replayed
            # thinking block's signature (see the LLM-call `except`).
            thinking_backstop_used = False
            # The last request a call was sent and the usage reported for it.
            # Threshold decisions count that request as the provider priced it
            # and estimate only what was appended since. A message rewritten
            # in place since (pruning, the image guard) is adjusted for by
            # estimate; a history that no longer lines up with the request
            # (compaction, truncation) or a model switch voids the anchor.
            # See `UsageAnchor.token_count`.
            anchor: UsageAnchor | None = None
            # Tighter image limits for the rest of this run, each set at most
            # once, after the provider refused a request for its size or for
            # its image count (see the LLM-call `except`). None: the
            # configured limits apply.
            image_byte_budget: int | None = None
            image_cap: int | None = None

            while True:
                # The "step" as seen by events/output is turn_count + 1
                # (turn_count starts at 0 and increments in Phase 5)
                step = state.turn_count + 1

                # ===== PHASE 1: SETUP =====
                if context.is_aborted:
                    return AgentOutput(
                        execution_id=context.execution_id,
                        status=ExecutionStatus.CANCELLED,
                        started_at=started_at,
                        completed_at=datetime.now(),
                        error="Execution aborted",
                        messages=list(state.messages),
                        usage=total_usage,
                        steps=step,
                        tool_calls=all_tool_calls,
                        events=collected_events,
                        reasoning_artifact=last_artifact,
                        reasoning_requested=reasoning_was_requested,
                    )

                is_last_step = (
                    step >= max_steps or state.budget_exhausted or doom_loop_final_step
                )

                # On the last step, force a text-only response. Where the
                # provider accepts it (``accepts_tool_choice_none``), the tools
                # stay and tool_choice="none" forbids them. On the Anthropic
                # route a thinking block's signature binds the tool set, so
                # dropping the tools would invalidate every block the step
                # replays. Elsewhere, a model whose history is full of tool
                # calls and that suddenly has no tools can answer with nothing
                # (Lyceum returned an empty answer) or with its tool-call
                # syntax as text (OpenRouter), and keeping the tools keeps the
                # cached prefix too. Providers not known to accept
                # tool_choice="none" withhold the tools. Skipped when
                # response_format is set: LiteLLM implements it on Claude as a
                # forced json_tool_call, which keeping tools + tool_choice="none"
                # would override — response_format wins, falling back to
                # withholding the tools instead.
                # Resolved here (not just before the call) so the compaction
                # sites below can send the same value: tool definitions sit at
                # the front of the cached prefix, so compacting with tools the
                # real call will not send breaks the match at the first block.
                forbid_tool_use = (
                    is_last_step
                    and bool(tool_schemas)
                    and response_format is None
                    and accepts_tool_choice_none(state.current_model)
                )
                step_tools = (
                    None if is_last_step and not forbid_tool_use else tool_schemas
                )

                # Normalize messages before LLM call
                normalized = normalize_messages(
                    list(state.messages), available_tool_names
                )

                # Request size: providers refuse a request over their byte
                # limit whatever its token count, and inline images are what
                # gets one there. Images are replaced with a placeholder, the
                # oldest turn's first (see `limit_inline_image_bytes`; the
                # newest turn's only over a limit the provider enforces), in
                # this request only — the history keeps them — before the
                # token check, so a compaction call below is sent the same,
                # size-limited prefix the real call is.
                limited = _within_image_budget(
                    normalized,
                    task_message,
                    image_byte_budget,
                    image_cap,
                    model=state.current_model,
                    tools=step_tools,
                )
                if limited is not normalized:
                    context.emit_event(
                        {
                            "type": "inline_images_removed",
                            "step": step,
                            "bytes_before": inline_image_bytes(normalized),
                            "bytes_after": inline_image_bytes(limited),
                            "images_before": image_count(normalized),
                            "images_after": image_count(limited),
                        }
                    )
                    normalized = limited

                # Proactive context management — prune/compact before LLM call if near threshold
                token_estimate = _context_tokens(
                    normalized, anchor, state.current_model
                )
                threshold = self._threshold_for(state.current_model)
                if token_estimate > threshold:
                    # Pruning is free, so try it first and use it for the
                    # threshold decision: if it alone gets us under, we never
                    # pay for a compaction call.
                    compact_succeeded = False
                    before_compact = normalized
                    # Pruning rewrites old tool results, so thinking blocks
                    # after the first rewrite would be rejected on replay.
                    pruned = _without_blocks_after_edit(
                        normalized, prune_messages(normalized)
                    )
                    # Anchored too: the reported usage stays in force, less
                    # the estimate of what pruning took out of the request.
                    if _context_tokens(pruned, anchor, state.current_model) > threshold:
                        if state.compact_failure_count < 3:
                            # Compact the UN-pruned list: compact_messages
                            # replays the conversation's own prefix so the
                            # provider prompt cache hits. Pruning rewrites old
                            # tool bodies, which breaks that prefix and makes
                            # the (full-context) call cache-cold.
                            try:
                                compacted = compact_messages(
                                    normalized,
                                    model=self._compaction_model_for(
                                        state.current_model
                                    ),
                                    api_key=self.api_key,
                                    tools=step_tools,
                                    reasoning_kwargs=self._compaction_reasoning_kwargs(
                                        state.current_model
                                    ),
                                    context_model=state.current_model,
                                    task_message=task_message,
                                )
                            except Exception:
                                logger.warning(
                                    "Proactive compaction failed", exc_info=True
                                )
                                compacted = normalized
                            # Judge progress by an actual token delta, not by
                            # list identity. Identity is only a *sufficient*
                            # no-progress signal: a compaction that returned a
                            # new-but-not-smaller history also did no work, and
                            # reading that as success both resets the breaker
                            # and installs the larger history — so a compaction
                            # that consistently grows the conversation buys an
                            # extra full-context call every step, forever, with
                            # the guard that exists to stop it never engaging.
                            # Both sides on the heuristic: the compacted history
                            # has never been sent, so it has no usage to anchor.
                            compact_succeeded = estimate_token_count(
                                compacted
                            ) < estimate_token_count(normalized)
                            if not compact_succeeded:
                                state = state.with_compact_failure()
                            else:
                                pruned = compacted
                                # Persist the compacted history so the rest of
                                # this step (and the Phase 5 compaction check,
                                # which rebuilds from state.messages) works off
                                # it instead of compacting the same history a
                                # second time. Reset the breaker: it counts
                                # CONSECUTIVE failures, so a success clears it.
                                state = state.recover(
                                    messages=compacted,
                                    reason="proactive_compact",
                                    compact_failure_count=0,
                                )
                    normalized = pruned
                    # `succeeded` distinguishes a real compaction from the
                    # cases where this event fires anyway: breaker tripped,
                    # compaction failed, or pruning alone got us under.
                    # `tokens_before` is the value the decision used and
                    # `tokens_after` the same count of what will be sent. They
                    # share a scale after pruning, but not after a compaction:
                    # a compacted history has never been sent, so it has only
                    # the heuristic, while `tokens_before` may be the
                    # provider's count. `estimate_before` and `estimate_after`
                    # are the heuristic on both sides, comparable in every
                    # case.
                    context.emit_event(
                        {
                            "type": "proactive_compact",
                            "step": step,
                            "tokens_before": token_estimate,
                            "tokens_after": _context_tokens(
                                normalized, anchor, state.current_model
                            ),
                            "estimate_before": estimate_token_count(before_compact),
                            "estimate_after": estimate_token_count(normalized),
                            "succeeded": compact_succeeded,
                        }
                    )

                # Emit step_started event
                context.emit_event(
                    {"type": "step_started", "step": step, "is_last_step": is_last_step}
                )

                # ===== PHASE 2: LLM CALL =====
                # Build call kwargs (model is set below after routing resolution)
                call_kwargs: dict[str, Any] = {
                    "messages": normalized,
                    "num_retries": 3,
                    "stream": False,
                }
                if self.max_tokens is not None:
                    call_kwargs["max_tokens"] = self.max_tokens
                if step_tools:
                    call_kwargs["tools"] = step_tools
                    if forbid_tool_use:
                        call_kwargs["tool_choice"] = "none"
                if response_format is not None:
                    call_kwargs["response_format"] = response_format

                # Resolve reasoning effort for the current model (cache hit on
                # repeat use; fallback models trigger lazy precheck — §3.1.1).
                # Route OpenAI reasoning models through the Responses bridge
                # and merge in the matching kwargs (top-level reasoning_effort
                # for non-Responses paths; effort+summary packed into extra_body
                # for Responses paths — see agentic/llm/routing.py for the
                # bug-avoidance rationale). ``loop_reasoning_call_kwargs`` also
                # asks a Responses route for encrypted reasoning, which the
                # next step replays.
                effective_effort = self._resolved_effort_for(state.current_model)
                routed_model = maybe_route_through_responses(
                    state.current_model, effective_effort
                )
                call_kwargs["model"] = routed_model
                call_kwargs.update(
                    loop_reasoning_call_kwargs(effective_effort, routed_model)
                )
                call_kwargs.update(
                    sampling_call_kwargs(
                        state.current_model, self.temperature, effective_effort
                    )
                )
                # Only with tools the model may call: OpenAI refuses the
                # parameter without tools, and on Anthropic litellm would fold
                # it into the tool_choice that forbids them.
                if (
                    self.parallel_tool_calls is not None
                    and step_tools
                    and not forbid_tool_use
                ):
                    skipped = self._parallel_tool_calls_skip_reason(
                        routed_model, response_format
                    )
                    if skipped is None:
                        call_kwargs["parallel_tool_calls"] = self.parallel_tool_calls
                    else:
                        self._log_parallel_tool_calls_skipped(routed_model, skipped)

                # Claude caches only up to explicit breakpoints. They go on
                # copies for this request: `normalized` and state.messages
                # stay unmarked, or the markers would pile up step by step.
                # A last step that withholds the agent's tools (a provider
                # that does not accept tool_choice="none") is skipped: tools
                # open the cached prefix, so it can match no earlier entry, and
                # the loop ends after it, so nothing would read what it wrote.
                # The Anthropic last step sends the same tools, so it is marked
                # and reads the prefix the earlier steps cached.
                if step_tools or not tool_schemas:
                    cached_messages, cached_tools = add_cache_breakpoints(
                        routed_model, normalized, step_tools
                    )
                    call_kwargs["messages"] = cached_messages
                    if cached_tools:
                        call_kwargs["tools"] = cached_tools

                # Streaming flag: read per-call, not module-level, so
                # monkeypatch.setenv works in tests.
                streaming_enabled = (
                    os.getenv("AGENT_LLM_STREAMING_ENABLED", "true").lower() == "true"
                )
                call_kwargs["stream"] = streaming_enabled
                if streaming_enabled:
                    call_kwargs["stream_options"] = {"include_usage": True}
                call_kwargs.update(_llm_timeout_kwargs(stream=streaming_enabled))

                # Call LLM. The key goes in here, inside the try: a missing
                # Berget / Lyceum key fails the step like a provider's 401.
                try:
                    response = litellm.completion(
                        **call_kwargs, **api_key_kwargs(routed_model, self.api_key)
                    )
                    # What this call was sent, unmarked: the usage it reports
                    # describes exactly this request.
                    sent_messages = normalized
                except Exception as llm_error:
                    # Backstop: a thinking block's signature binds the system
                    # prompt, the tools and every message before it. Should a
                    # history edit the loop does not guard slip through, the
                    # provider rejects the block; replaying no blocks at all is
                    # always accepted. Once per run — a second rejection means
                    # something else is wrong, and is handled as before.
                    if (
                        not thinking_backstop_used
                        and "bound to a different conversation" in str(llm_error)
                    ):
                        thinking_backstop_used = True
                        context.emit_event(
                            {
                                "type": "step_reset",
                                "step": step,
                                "reason": "thinking_signature_rejected",
                            }
                        )
                        state = state.recover(
                            messages=_without_thinking_blocks(state.messages),
                            reason="thinking_signature_rejected",
                        )
                        continue

                    error_type = classify_error(llm_error)

                    # Recovery: model fallback on rate limit
                    if (
                        error_type == "rate_limit"
                        and fallback_model
                        and state.current_model != fallback_model
                        and self._may_fall_back_to(fallback_model)
                    ):
                        context.emit_event(
                            {
                                "type": "model_fallback",
                                "step": step,
                                "from": state.current_model,
                                "to": fallback_model,
                            }
                        )
                        context.emit_event(
                            {
                                "type": "step_reset",
                                "step": step,
                                "reason": "rate_limit",
                            }
                        )
                        state = self._fall_back(state, fallback_model, step, context)
                        continue

                    # Recovery: send fewer images when the provider refuses
                    # the request for its size in bytes or for the number of
                    # images in it. Neither is a token problem: an inline
                    # image is large in bytes and cheap in tokens, so the
                    # compaction below would upload the refused payload again
                    # and the truncation after it would shed nothing. The
                    # request is retried with a tighter limit instead, which
                    # then holds for the rest of the run: half the image bytes
                    # that were sent, or an image count at the provider's
                    # threshold, the oldest turn's images going first. The
                    # byte limit is one the provider enforces, so the newest
                    # turn's images go too when they alone are over it. Each
                    # limit is tightened at most once per run, and only when
                    # that really takes an image out of this request, so this
                    # branch runs at most twice and cannot loop; a second
                    # refusal falls through to the paths below. A 413 caused
                    # by text rather than images still halves the image bytes
                    # for the rest of the run, and costs one more refused
                    # call before the compaction below; rare, and the
                    # compaction it then gets to is the same.
                    if error_type == "prompt_too_long":
                        shed_reason = None
                        tighter_bytes, tighter_cap = image_byte_budget, image_cap
                        if image_byte_budget is None and is_request_too_large(
                            llm_error
                        ):
                            shed_reason = "request_too_large"
                            tighter_bytes = inline_image_bytes(normalized) // 2
                        elif image_cap is None and is_too_many_images(llm_error):
                            shed_reason = "too_many_images"
                            sent_images = image_count(normalized)
                            tighter_cap = (
                                _MANY_IMAGE_THRESHOLD
                                if sent_images > _MANY_IMAGE_THRESHOLD
                                else sent_images // 2
                            )
                        # A limit of 0 means "no limit" to the guard, and
                        # there is nothing to shed then anyway. The guard
                        # hands back the same list when it removed nothing.
                        tighter = (
                            tighter_bytes
                            if shed_reason == "request_too_large"
                            else tighter_cap
                        )
                        if (
                            shed_reason
                            and tighter
                            and _within_image_budget(
                                normalized,
                                task_message,
                                tighter_bytes,
                                tighter_cap,
                                model=state.current_model,
                                tools=step_tools,
                            )
                            is not normalized
                        ):
                            image_byte_budget, image_cap = tighter_bytes, tighter_cap
                            context.emit_event(
                                {
                                    "type": "image_limit_tightened",
                                    "step": step,
                                    "reason": shed_reason,
                                    "max_bytes": image_byte_budget,
                                    "max_images": image_cap,
                                }
                            )
                            context.emit_event(
                                {
                                    "type": "step_reset",
                                    "step": step,
                                    "reason": shed_reason,
                                }
                            )
                            continue

                    # Recovery: reactive compact on prompt too long
                    if (
                        error_type == "prompt_too_long"
                        and not state.has_attempted_compact
                        and state.compact_failure_count < 3
                    ):
                        context.emit_event({"type": "reactive_compact", "step": step})
                        context.emit_event(
                            {
                                "type": "step_reset",
                                "step": step,
                                "reason": "prompt_too_long",
                            }
                        )
                        try:
                            current = list(state.messages)
                            pruned = _within_image_budget(
                                _without_blocks_after_edit(
                                    current, prune_messages(current)
                                ),
                                task_message,
                                image_byte_budget,
                                image_cap,
                                model=state.current_model,
                                tools=step_tools,
                            )
                            compacted = compact_messages(
                                pruned,
                                model=self._compaction_model_for(state.current_model),
                                api_key=self.api_key,
                                tools=step_tools,
                                reasoning_kwargs=self._compaction_reasoning_kwargs(
                                    state.current_model
                                ),
                                context_model=state.current_model,
                                task_message=task_message,
                            )
                            # Measure work done, not list identity. Identity is
                            # only a *sufficient* no-progress signal (see the
                            # compact_messages docstring); a compaction that
                            # returned a new-but-not-smaller history also did
                            # nothing, and reading that as success clears both
                            # guards on this branch — the latch below and the
                            # failure counter — while `continue` skips the
                            # turn_count increment, so `max_steps` is never
                            # consulted. The result was a fixed point: a hung
                            # worker burning one full-context call per
                            # iteration, forever, on the user's own API key.
                            # Requiring a strict decrease makes the branch
                            # provably terminating: the installed history's
                            # token count is a non-negative integer that
                            # strictly decreases on every re-arm.
                            pruned_tokens = estimate_token_count(pruned)
                            made_progress = (
                                estimate_token_count(compacted) < pruned_tokens
                            )
                            truncate_shrank = False
                            if not made_progress:
                                # Last resort: deterministic truncation. Makes
                                # no LLM call, so unlike compaction (which
                                # would re-send a prompt the provider just
                                # rejected) it does not raise. Its two
                                # postconditions — lands under `target`, never
                                # collapses to the system message alone — are
                                # enforced by explicit checks that fail safe:
                                # on a violation it logs and hands back the
                                # input unchanged rather than a broken history.
                                # Both matter because we persist its result and
                                # have no recovery left after this.
                                target = int(
                                    self._threshold_for(state.current_model) * 0.5
                                )
                                truncated = _without_blocks_after_edit(
                                    compacted,
                                    truncate_messages(
                                        compacted, target, task_message=task_message
                                    ),
                                )
                                before_tokens = estimate_token_count(compacted)
                                after_tokens = estimate_token_count(truncated)
                                # Measure work done, not list identity:
                                # truncate_messages rebuilds dicts through
                                # normalize_messages, so a no-op hands back a
                                # new-but-equal list and an identity check
                                # reports success for a truncation that shed
                                # nothing.
                                truncate_shrank = after_tokens < before_tokens
                                context.emit_event(
                                    {
                                        "type": "reactive_truncate",
                                        "step": step,
                                        "before_tokens": before_tokens,
                                        "after_tokens": after_tokens,
                                        "succeeded": truncate_shrank,
                                    }
                                )
                                compacted = truncated
                            # `has_attempted_compact` gates this whole branch, so
                            # leaving it latched forever means a run that
                            # recovered at step 3 has no recovery left at step
                            # 40. Clear it whenever the history actually got
                            # smaller — that is a genuine recovery, and the
                            # next attempt works on different (smaller) input.
                            # Keep it set when nothing shrank: re-arming on an
                            # unshrinkable history would retry forever.
                            shrank = made_progress or truncate_shrank
                            state = state.recover(
                                messages=compacted,
                                reason="reactive_compact"
                                if made_progress
                                else "compact_failed",
                                has_attempted_compact=not shrank,
                                compact_failure_count=0
                                if made_progress
                                else state.compact_failure_count + 1,
                            )
                            continue
                        except Exception:
                            # No `continue` here, deliberately: the history is
                            # unchanged, so retrying would re-send the prompt
                            # the provider just rejected and fail identically.
                            # Control falls through to the bare `raise` below,
                            # which means any state we set here is discarded
                            # when the frame unwinds — so log instead. Without
                            # this an operator asking "why didn't compaction
                            # rescue this run" gets no signal at all: the run
                            # surfaces the original ContextWindowExceededError
                            # and the real cause is never recorded anywhere.
                            logger.warning(
                                "Reactive compaction raised; no recovery left "
                                "for this run",
                                exc_info=True,
                            )

                    # Recovery: model fallback on server error
                    if (
                        error_type == "model_error"
                        and fallback_model
                        and state.current_model != fallback_model
                        and self._may_fall_back_to(fallback_model)
                    ):
                        context.emit_event(
                            {
                                "type": "model_fallback",
                                "step": step,
                                "from": state.current_model,
                                "to": fallback_model,
                            }
                        )
                        context.emit_event(
                            {
                                "type": "step_reset",
                                "step": step,
                                "reason": "model_error",
                            }
                        )
                        state = self._fall_back(state, fallback_model, step, context)
                        continue

                    # Unrecoverable — re-raise to outer exception handler
                    raise

                # Unpack the response — streaming path uses accumulate_stream;
                # non-streaming preserves today's behavior. Both branches define
                # `assistant_msg`, `finish_reason`, and `usage` for the rest of
                # the iteration to consume.
                if streaming_enabled:
                    from agentic.llm.streaming import (
                        AbortedError,
                        StreamPartialError,
                        accumulate_stream,
                    )

                    # Content deltas pass through the final-answer rule
                    # (``clean_final_answer``) as they arrive, so the stream
                    # never shows a trailing end-of-turn token or tool-call
                    # markup that the run's answer would not contain.
                    answer_filter = StreamingAnswerFilter(
                        lambda d, _step=step: context.emit_delta_event(
                            {"type": "content_delta", "step": _step, "delta": d}
                        )
                    )
                    try:
                        assistant_msg, finish_reason, usage = accumulate_stream(
                            response,
                            on_content_delta=answer_filter.feed,
                            on_reasoning_delta=lambda d, _step=step: (
                                context.emit_delta_event(
                                    {
                                        "type": "reasoning_delta",
                                        "step": _step,
                                        "source": "thinking",
                                        "delta": d,
                                    }
                                )
                            ),
                            abort_signal=context.abort_signal,
                            model=state.current_model,
                        )
                        answer_filter.finish()
                    except AbortedError:
                        # B2 v3: streaming abort produces the same AgentOutput shape
                        # as the existing non-streaming abort path at line 444-456.
                        return AgentOutput(
                            execution_id=context.execution_id,
                            status=ExecutionStatus.CANCELLED,
                            started_at=started_at,
                            completed_at=datetime.now(),
                            error="Execution aborted",
                            messages=list(state.messages),
                            usage=total_usage,
                            steps=step,
                            tool_calls=all_tool_calls,
                            events=collected_events,
                            reasoning_artifact=last_artifact,
                            reasoning_requested=reasoning_was_requested,
                        )
                    except StreamPartialError as e:
                        # M5: emit synthetic terminal events so partial content
                        # is preserved (live FE keeps showing what it had; events
                        # persisted by the route layer once Task 14 lands).
                        # Under the final-answer rule, as the deltas were.
                        partial = clean_final_answer(e.partial_content)
                        if partial:
                            context.emit_event(
                                {
                                    "type": "chunk",
                                    "content": partial,
                                }
                            )
                        if e.partial_reasoning:
                            context.emit_event(
                                {
                                    "type": "reasoning",
                                    "step": step,
                                    "source": "thinking",
                                    "content": e.partial_reasoning,
                                }
                            )
                        context.emit_event(
                            {"type": "error", "error": redact(str(e)), "step": step}
                        )
                        raise
                else:
                    # Kill-switch-off path — preserves today's exact behavior
                    assistant_msg = response.choices[0].message
                    finish_reason = response.choices[0].finish_reason
                    usage = self._extract_usage(response)

                # Accumulate usage — `usage` was set in the streaming/non-streaming
                # branches above. Iterate the running-total dict's keys so any new
                # fields (reasoning_tokens, cached_tokens) are also rolled up.
                step_usage = usage
                anchor = usage_anchor(sent_messages, step_usage, state.current_model)
                if step_usage:
                    for k in total_usage:
                        total_usage[k] += step_usage.get(k, 0)

                # Budget enforcement: consume tokens and check limits. The
                # warning is appended after this step's tool results (Phase 5).
                # On the anthropic route it goes in as a user message,
                # pre-wrapped in the same <system-context> marker
                # normalize_messages puts on injected system messages: a
                # Claude thinking block's signature binds every message before
                # it and the top-level system prompt, and a real system
                # message mid-run is folded into that prompt by LiteLLM,
                # which would invalidate the blocks the next step replays.
                # Elsewhere a system message costs nothing extra and keeps the
                # warning's framing — a plain user message there would also
                # cost context: on the OpenAI Responses route it becomes the
                # "latest user message", after which the API discards earlier
                # reasoning.
                budget_msg: dict[str, Any] | None = None
                if context.budget and step_usage:
                    context.budget.consume(step_usage.get("total_tokens", 0))
                    if context.budget.exceeded:
                        state = state.with_budget_exhausted()
                    elif context.budget.remaining < (context.budget.max_tokens * 0.15):
                        warning_text = (
                            f"BUDGET WARNING: You have approximately "
                            f"{context.budget.remaining} tokens remaining. "
                            "Wrap up your work efficiently. Avoid unnecessary "
                            "tool calls."
                        )
                        if _on_anthropic_route(state.current_model):
                            budget_msg = {
                                "role": "user",
                                "content": (
                                    f"<system-context>\n{warning_text}\n"
                                    "</system-context>"
                                ),
                                "_injected": True,
                            }
                        else:
                            budget_msg = {
                                "role": "system",
                                "content": warning_text,
                                "_injected": True,
                            }

                # Check abort after (potentially slow) LLM call
                if context.is_aborted:
                    return AgentOutput(
                        execution_id=context.execution_id,
                        status=ExecutionStatus.CANCELLED,
                        started_at=started_at,
                        completed_at=datetime.now(),
                        error="Execution aborted",
                        messages=list(state.messages),
                        usage=total_usage,
                        steps=step,
                        tool_calls=all_tool_calls,
                        events=collected_events,
                        reasoning_artifact=last_artifact,
                        reasoning_requested=reasoning_was_requested,
                    )

                # Determine if the LLM requested tool calls
                has_tool_calls = (
                    tools
                    and assistant_msg.tool_calls
                    and isinstance(assistant_msg.tool_calls, list)
                    and len(assistant_msg.tool_calls) > 0
                )

                # Append assistant message to conversation
                msg_dict: dict[str, Any] = {
                    "role": "assistant",
                    "content": assistant_msg.content,
                }
                if has_tool_calls and is_last_step:
                    # The loop ends here and runs no tool, so the calls are not
                    # stored: an assistant message with tool calls and no tool
                    # results after it is refused (HTTP 400) when the next turn
                    # replays the history. The last step forbids tool use
                    # (tool_choice "none") or offers no tools; an upstream that
                    # ignores that still gets here. With no text beside the
                    # calls the answer is None on both paths (a stream
                    # assembles "", a plain response has None).
                    if not assistant_msg.content:
                        assistant_msg.content = None
                        msg_dict["content"] = None
                    logger.warning(
                        "last_step_tool_calls_dropped",
                        extra={
                            "model": state.current_model,
                            "step": step,
                            "tool_calls": len(assistant_msg.tool_calls),
                        },
                    )
                elif has_tool_calls:
                    msg_dict["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in assistant_msg.tool_calls
                    ]

                # The artifact goes on the message twice. `reasoning` is the
                # host-facing record (normalize_messages strips it); the replay
                # fields are what the provider reads on the next step. Without
                # them Claude stops thinking after the first tool step — with no
                # thinking blocks anywhere in the history, LiteLLM
                # (modify_params) drops `thinking` from the request — and
                # OpenAI loses its reasoning items.
                artifact = extract_reasoning_artifact(
                    model=state.current_model,
                    assembled_message=assistant_msg,
                    final_response=response,
                    requested_effort=self._resolved_effort_for(state.current_model),
                )
                if artifact is not None:
                    msg_dict["reasoning"] = artifact.model_dump(exclude_none=True)
                    msg_dict.update(reasoning_replay_fields(artifact))
                    last_artifact = artifact

                working_messages = list(state.messages) + [msg_dict]

                # Emit reasoning from LiteLLM's reasoning_content field
                # (Claude thinking blocks, OpenAI o-series reasoning)
                reasoning_text = getattr(assistant_msg, "reasoning_content", None)
                if reasoning_text:
                    context.emit_event(
                        {
                            "type": "reasoning",
                            "step": step,
                            "content": reasoning_text,
                            "source": "thinking",
                        }
                    )

                # Emit intermediary content when the LLM explains its
                # thinking alongside tool calls.
                # NOTE: gated off in streaming mode — the prose was already
                # streamed via content_delta to the chat bubble; emitting it
                # again here as a reasoning event would duplicate.
                if has_tool_calls and assistant_msg.content and not streaming_enabled:
                    context.emit_event(
                        {
                            "type": "reasoning",
                            "step": step,
                            "content": assistant_msg.content,
                        }
                    )

                # ===== PHASE 3: DECISION =====
                if finish_reason == "stop" or not has_tool_calls or is_last_step:
                    # Check for truncated output (finish_reason = "length" or "max_tokens")
                    output_issue = classify_finish_reason(finish_reason)
                    if output_issue == "max_output_tokens" and not is_last_step:
                        if state.output_recovery_count < 3:
                            recovery_msg = {
                                "role": "user",
                                "content": (
                                    "Your output was truncated. Continue exactly "
                                    "where you left off — no recap, no apology."
                                ),
                                "_injected": True,
                            }
                            context.emit_event(
                                {
                                    "type": "output_recovery",
                                    "step": step,
                                    "attempt": state.output_recovery_count + 1,
                                }
                            )
                            context.emit_event(
                                {
                                    "type": "step_reset",
                                    "step": step,
                                    "reason": "output_recovery",
                                }
                            )
                            state = state.with_output_recovery(
                                messages=working_messages + [recovery_msg]
                            )
                            continue
                        # 3 attempts exhausted — return partial content (fall through)

                    # Emit step_completed before returning
                    context.emit_event(
                        {
                            "type": "step_completed",
                            "step": step,
                            "finish_reason": finish_reason,
                            "has_tool_calls": has_tool_calls,
                        }
                    )
                    break

                # ===== PHASE 4: TOOL EXECUTION =====
                # Partition into concurrent-safe and exclusive
                concurrent_calls = []
                exclusive_calls = []
                for tc in assistant_msg.tool_calls:
                    tool_name = tc.function.name
                    tool_def = tools.get(tool_name) if tools else None
                    if tool_def and tool_def.is_concurrency_safe:
                        concurrent_calls.append(tc)
                    else:
                        exclusive_calls.append(tc)

                # Collect deferred user messages (multimodal images) across
                # both concurrent and exclusive calls. All tool messages must
                # appear before any user messages — LLM APIs require all tool
                # responses for a given assistant message to be consecutive.
                deferred_image_msgs = []

                # Execute concurrent-safe tools in parallel.
                # ThreadPoolExecutor.submit() does NOT propagate the caller's
                # contextvars to workers (stdlib's _WorkItem.run() invokes
                # fn() directly, not via Context.run()). Capture a FRESH
                # copy of the parent context per submission and submit
                # ``ctx.run`` so each worker runs inside its own copy of the
                # live ContextVar bindings. A single shared ctx would fail:
                # ``Context.run()`` can only be entered once per Context
                # object, so concurrent submissions would race and crash
                # with "cannot enter context: ... is already entered".
                #
                # This is the path consumers (e.g. powabase-ai's
                # billing_context) rely on to propagate the current run_id
                # into wrapped tool handlers; without ctx.run, workers see
                # ContextVar defaults and downstream billing falls back to
                # non-deterministic ids → retries double-charge.
                if concurrent_calls:
                    with ThreadPoolExecutor(max_workers=len(concurrent_calls)) as pool:
                        futures = {}
                        for tc in concurrent_calls:
                            futures[
                                pool.submit(
                                    contextvars.copy_context().run,
                                    self._execute_single_tool,
                                    tc,
                                    tools,
                                    context,
                                    step,
                                    tool_rules,
                                    hooks,
                                )
                            ] = tc
                        for future in as_completed(futures):
                            tc = futures[future]
                            result, record = future.result()
                            all_tool_calls.append(record)
                            tool_msg, user_msg = _build_tool_message(
                                tc.id, result, tc.function.name
                            )
                            working_messages.append(tool_msg)
                            if user_msg:
                                deferred_image_msgs.append(user_msg)
                            recent_calls.append(
                                (tc.function.name, tc.function.arguments, tc.id)
                            )

                # Execute exclusive tools sequentially
                for tc in exclusive_calls:
                    if context.is_aborted:
                        break
                    result, record = self._execute_single_tool(
                        tc, tools, context, step, tool_rules, hooks
                    )
                    all_tool_calls.append(record)
                    tool_msg, user_msg = _build_tool_message(
                        tc.id, result, tc.function.name
                    )
                    working_messages.append(tool_msg)
                    if user_msg:
                        deferred_image_msgs.append(user_msg)
                    recent_calls.append(
                        (tc.function.name, tc.function.arguments, tc.id)
                    )

                # Append multimodal image messages after ALL tool messages
                working_messages.extend(deferred_image_msgs)

                # Emit step_completed after all tool calls are done
                context.emit_event(
                    {
                        "type": "step_completed",
                        "step": step,
                        "finish_reason": finish_reason,
                        "has_tool_calls": has_tool_calls,
                    }
                )

                # Check abort after tool execution
                if context.is_aborted:
                    return AgentOutput(
                        execution_id=context.execution_id,
                        status=ExecutionStatus.CANCELLED,
                        started_at=started_at,
                        completed_at=datetime.now(),
                        error="Execution aborted during tool execution",
                        messages=working_messages,
                        usage=total_usage,
                        steps=step,
                        tool_calls=all_tool_calls,
                        events=collected_events,
                        reasoning_artifact=last_artifact,
                        reasoning_requested=reasoning_was_requested,
                    )

                # Repeated-call guard: the last 3 calls run were identical
                # (same tool, same raw arguments). A model stuck on a call
                # gets the same result each time, so the run is steered out
                # instead of failed: the first time, a notice on the repeated
                # call's result tells the model so; the second time, the next
                # step is the final, tool-less answer step (as on the
                # max_steps last step). A run that has had a warning and
                # ends without an answer fails (after the loop). The notice goes on the
                # tool result rather than in a message of its own: it is new
                # in this step (no cached prefix or thinking signature covers
                # it), and it needs no role a provider might refuse mid-run.
                if (
                    len(recent_calls) >= 3
                    and recent_calls[-1][:2] == recent_calls[-2][:2]
                    and recent_calls[-1][:2] == recent_calls[-3][:2]
                ):
                    repeated_tool, _, repeated_id = recent_calls[-1]
                    recent_calls.clear()
                    doom_loop_detections += 1
                    doom_loop_final_step = doom_loop_detections >= 2
                    context.emit_event(
                        {
                            "type": "doom_loop_warning",
                            "step": step,
                            "tool_name": repeated_tool,
                            "repeats": 3,
                            "detection": doom_loop_detections,
                            "forced_final_answer": doom_loop_final_step,
                        }
                    )
                    working_messages = _with_repeated_call_notice(
                        working_messages,
                        repeated_id,
                        _repeated_call_notice(repeated_tool, doom_loop_final_step),
                    )

                # Compaction check: summarize history if context is growing large
                # Measured on the request the next call would send (normalized,
                # within the image byte budget), so the usage anchor applies.
                over_threshold = _context_tokens(
                    _within_image_budget(
                        normalize_messages(
                            list(working_messages), available_tool_names
                        ),
                        task_message,
                        image_byte_budget,
                        image_cap,
                        model=state.current_model,
                        tools=step_tools,
                    ),
                    anchor,
                    state.current_model,
                ) > self._threshold_for(state.current_model)
                if over_threshold and state.compact_failure_count < 3:
                    context.emit_event(
                        {
                            "type": "compaction",
                            "step": step,
                            "message_count": len(working_messages),
                        }
                    )
                    # `working_messages` here is assembled from model_dump() +
                    # session history and is NOT pre-normalized, unlike the
                    # proactive site — and compact_messages' own try covers
                    # only the litellm call, so normalize_messages can raise
                    # straight out of it (a `tool_calls` that is not a list
                    # gives TypeError). This was the one compaction site
                    # without a guard.
                    #
                    # The summarization call is sent the size-limited list,
                    # like the real call. That list is bound once: on a
                    # failure `compact_messages` hands its input back, and
                    # judging progress against the unlimited history would
                    # read the removed images as work done, clear the breaker
                    # on a failure and store the placeholders as the history.
                    limited_working = _within_image_budget(
                        working_messages,
                        task_message,
                        image_byte_budget,
                        image_cap,
                        model=state.current_model,
                        tools=step_tools,
                    )
                    try:
                        compacted = compact_messages(
                            limited_working,
                            model=self._compaction_model_for(state.current_model),
                            api_key=self.api_key,
                            tools=step_tools,
                            reasoning_kwargs=self._compaction_reasoning_kwargs(
                                state.current_model
                            ),
                            context_model=state.current_model,
                            task_message=task_message,
                        )
                    except Exception:
                        logger.warning("Phase 5 compaction failed", exc_info=True)
                        compacted = limited_working
                    # Size, not identity: a compaction that returned a
                    # new-but-not-smaller history did no work, and calling that
                    # success resets the breaker that is supposed to stop us
                    # paying for a full-context call on every subsequent step.
                    if estimate_token_count(compacted) < estimate_token_count(
                        limited_working
                    ):
                        working_messages = compacted
                        # Breaker counts CONSECUTIVE failures — clear on success.
                        state = state.with_compact_success()
                    else:
                        state = state.with_compact_failure()

                # ===== PHASE 5: CONTINUATION =====
                if budget_msg is not None:
                    working_messages.append(budget_msg)
                state = state.next_turn(messages=working_messages)

            # Build final output. The final-answer rule (clean_final_answer):
            # end-of-turn tokens the answer ends with are stripped; an answer
            # holding tool-call markup (a tool call the model wrote as text)
            # is not an answer, and is withheld the way an empty answer comes
            # back -- the run completes without content -- and logged without
            # the text. The stored message gets the same content, and a
            # streamed answer was filtered by the same rule.
            content = _final_answer(
                assistant_msg.content, context, state.current_model, step
            )
            if content != assistant_msg.content:
                working_messages[-1] = {**working_messages[-1], "content": content}

            # The repeated-call guard warned in this run and the run ends
            # without an answer: the run fails as the guard used to fail it.
            # That covers the final step the guard forced (second detection),
            # and also a run that ends after the first detection on the
            # max_steps or budget last step (a small max_steps ends it before
            # a second detection can), or on a step that answers nothing. A
            # stuck run must not come back COMPLETED with no content.
            # Whitespace is no answer: a model often sends "\n\n" beside a
            # tool call, and on the last step only that is left once the
            # call is dropped.
            answered = content.strip() if isinstance(content, str) else content
            if doom_loop_detections and not answered:
                return AgentOutput(
                    execution_id=context.execution_id,
                    status=ExecutionStatus.FAILED,
                    started_at=started_at,
                    completed_at=datetime.now(),
                    error=(
                        "Doom loop detected: 3 identical tool calls in a row"
                        + (
                            ", twice, and the final answer step produced no answer"
                            if doom_loop_final_step
                            else ", and the run ended without an answer"
                        )
                    ),
                    messages=working_messages,
                    usage=total_usage,
                    steps=step,
                    tool_calls=all_tool_calls,
                    events=collected_events,
                    reasoning_artifact=last_artifact,
                    reasoning_requested=reasoning_was_requested,
                )

            # PreResponse hook: allow hooks to inspect/block/modify final output
            if hooks and content:
                from agentic.agent.hooks import run_hooks

                pre_response = run_hooks(
                    "PreResponse", "", {}, content, hooks, context=context
                )
                _emit_hook_executions(context, pre_response)
                if pre_response.blocked:
                    content = (
                        f"[Response blocked: "
                        f"{pre_response.message or 'PreResponse hook denied'}]"
                    )
                elif pre_response.modified_output is not None:
                    content = pre_response.modified_output

            # OnRunComplete hook — fire-and-forget after successful run
            if hooks:
                from agentic.agent.hooks import run_hooks as _run_hooks_complete

                context.emit_event(
                    {"type": "on_run_complete", "status": "completed", "steps": step}
                )
                on_complete = _run_hooks_complete(
                    "OnRunComplete",
                    "",
                    {"status": "completed", "content": content or "", "steps": step},
                    None,
                    hooks,
                    context=context,
                )
                _emit_hook_executions(context, on_complete)

            return AgentOutput(
                execution_id=context.execution_id,
                status=ExecutionStatus.COMPLETED,
                started_at=started_at,
                completed_at=datetime.now(),
                content=content,
                messages=working_messages,
                usage=total_usage,
                steps=step,
                tool_calls=all_tool_calls,
                events=collected_events,
                reasoning_artifact=last_artifact,
                reasoning_requested=reasoning_was_requested,
            )

        except Exception as e:
            logger.error("Agent execution failed: %s", e, exc_info=True)
            return AgentOutput(
                execution_id=context.execution_id,
                status=ExecutionStatus.FAILED,
                started_at=started_at,
                completed_at=datetime.now(),
                error=redact(str(e)),
                messages=self._build_messages(input, session),
                reasoning_artifact=last_artifact,
                reasoning_requested=reasoning_was_requested,
            )
        finally:
            if timer is not None:
                timer.cancel()

    async def arun(
        self,
        input: str | list[dict[str, Any]],
        session: AgentSession | None = None,
        context: ExecutionContext | None = None,
    ) -> AgentOutput:
        """
        Async version of run().

        Execute the agent asynchronously with the given input. The content
        follows the final-answer rule (``agentic.llm.clean_final_answer``), as
        in ``run()``: None, with ``final_answer_withheld`` emitted on the
        context, when the answer holds tool-call markup.

        Args:
            input: The user input. Can be a string or a list of message dicts.
            session: Optional session for multi-turn conversations.
            context: Optional execution context.

        Returns:
            AgentOutput containing the response and execution metadata.

        Example:
            >>> output = await agent.arun("Hello!")
            >>> print(output.content)
        """
        # Create execution context if not provided
        if context is None:
            context = ExecutionContext(
                session_id=session.session_id if session else None,
            )

        started_at = datetime.now()

        try:
            # Build messages list
            messages = self._build_messages(input, session)

            # Call LLM via litellm (async)
            response = await litellm.acompletion(
                model=self.model,
                messages=messages,
                num_retries=3,
                **sampling_call_kwargs(self.model, self.temperature, None),
                **(
                    {"max_tokens": self.max_tokens}
                    if self.max_tokens is not None
                    else {}
                ),
                **api_key_kwargs(self.model, self.api_key),
            )

            # The response content under the final-answer rule, as in run().
            content = _final_answer(
                response.choices[0].message.content, context, self.model, 1
            )

            # Extract usage (including extended token details)
            usage = self._extract_usage(response)

            # Add assistant message to messages list
            messages.append({"role": "assistant", "content": content})

            return AgentOutput(
                execution_id=context.execution_id,
                status=ExecutionStatus.COMPLETED,
                started_at=started_at,
                completed_at=datetime.now(),
                content=content,
                messages=messages,
                usage=usage,
            )

        except Exception as e:
            logger.error("Agent async execution failed: %s", e, exc_info=True)
            return AgentOutput(
                execution_id=context.execution_id,
                status=ExecutionStatus.FAILED,
                started_at=started_at,
                completed_at=datetime.now(),
                error=redact(str(e)),
                messages=self._build_messages(input, session),
            )

    def stream(
        self,
        input: str | list[dict[str, Any]],
        session: AgentSession | None = None,
        context: ExecutionContext | None = None,
        *,
        on_content_delta: Callable[[str], None] | None = None,
        on_reasoning_delta: Callable[[str], None] | None = None,
    ) -> Generator[str, None, AgentOutput]:
        """Stream the agent's response, yielding content chunks; return an
        AgentOutput with the reasoning artifact populated.

        A ``provider_keys_scope`` open when this is called stays in force for
        the whole iteration, also when the generator is consumed after the
        block has closed (``agentic.llm.provider_keys.scope_iterator``).
        """
        return scope_iterator(
            self._stream(
                input,
                session,
                context,
                on_content_delta=on_content_delta,
                on_reasoning_delta=on_reasoning_delta,
            )
        )

    def _stream(
        self,
        input: str | list[dict[str, Any]],
        session: AgentSession | None = None,
        context: ExecutionContext | None = None,
        *,
        on_content_delta: Callable[[str], None] | None = None,
        on_reasoning_delta: Callable[[str], None] | None = None,
    ) -> Generator[str, None, AgentOutput]:
        """The generator behind :meth:`stream`.

        Delegates chunk parsing to ``accumulate_stream`` on a worker thread so
        per-token deltas can be observed via the optional callbacks while the
        assembled message (thinking_blocks + provider-specific fields) still
        feeds ``extract_reasoning_artifact`` at end of stream.

        The answer follows the final-answer rule
        (``agentic.llm.clean_final_answer``), as in ``run()``: the yielded
        chunks and ``on_content_delta`` pass through it as they arrive, and
        the returned and stored content is the cleaned answer. An answer with
        tool-call markup comes back as None, and ``final_answer_withheld`` is
        emitted on the context.
        """
        from agentic.llm.streaming import accumulate_stream

        if context is None:
            context = ExecutionContext(
                session_id=session.session_id if session else None,
            )

        started_at = datetime.now()
        messages = self._build_messages(input, session)
        effort = self._resolved_effort_for(self.model)
        reasoning_was_requested = effort is not None
        abort_signal = getattr(context, "abort_signal", None)

        response = None
        worker: threading.Thread | None = None
        yield_queue: queue.Queue = queue.Queue()
        sentinel = object()
        result_holder: dict[str, Any] = {}

        try:
            # Apply reasoning_effort to the LLM call. Without these kwargs, a
            # reasoning-capable model used by an agent with reasoning_effort
            # set will silently NOT reason — start event says
            # reasoning_requested=true but no thinking content is produced.
            # Mirrors the ReAct path's call-kwarg assembly.
            routed_model = maybe_route_through_responses(self.model, effort)
            call_kwargs: dict[str, Any] = {
                "model": routed_model,
                "messages": messages,
                "stream": True,
                "stream_options": {"include_usage": True},
                "num_retries": 3,
                **_llm_timeout_kwargs(stream=True),
                **sampling_call_kwargs(self.model, self.temperature, effort),
            }
            if self.max_tokens is not None:
                call_kwargs["max_tokens"] = self.max_tokens
            call_kwargs.update(reasoning_call_kwargs(effort, routed_model))

            response = litellm.completion(
                **call_kwargs, **api_key_kwargs(routed_model, self.api_key)
            )

            def _on_content(d: str) -> None:
                yield_queue.put(d)
                if on_content_delta is not None:
                    on_content_delta(d)

            # Content deltas pass through the final-answer rule as they
            # arrive, as in run(): the chunks and on_content_delta never show
            # a trailing end-of-turn token or tool-call markup that the
            # returned answer would not contain.
            answer_filter = StreamingAnswerFilter(_on_content)

            def _on_reasoning(d: str) -> None:
                if on_reasoning_delta is not None:
                    on_reasoning_delta(d)

            def _worker() -> None:
                try:
                    msg, _finish_reason, usage = accumulate_stream(
                        response,
                        on_content_delta=answer_filter.feed,
                        on_reasoning_delta=_on_reasoning,
                        abort_signal=abort_signal,
                        model=self.model,
                    )
                    answer_filter.finish()
                    result_holder["msg"] = msg
                    result_holder["usage"] = usage
                except Exception as worker_exc:
                    result_holder["error"] = worker_exc
                finally:
                    yield_queue.put(sentinel)

            # Run the worker in a COPY of the caller's context, as the
            # concurrent-tool path does. The stream is consumed on this
            # thread, so litellm's callbacks are fired from it; a bare Thread
            # starts with an empty context, and those callbacks would read
            # every ContextVar the caller set at its default.
            worker = threading.Thread(
                target=contextvars.copy_context().run, args=(_worker,), daemon=True
            )
            worker.start()

            try:
                while True:
                    item = yield_queue.get()
                    if item is sentinel:
                        break
                    yield item
            except GeneratorExit:
                # Consumer closed the generator (FE disconnect, Flask
                # teardown, etc.). GeneratorExit inherits from BaseException
                # — `except Exception` wouldn't catch it. Signal abort so
                # accumulate_stream stops polling and closes the underlying
                # litellm stream; then join the worker before re-raising.
                if abort_signal is not None:
                    abort_signal.set()
                raise

            worker.join(timeout=5)
            if worker.is_alive():
                raise RuntimeError("stream worker did not complete within 5s")

            if "error" in result_holder:
                raise result_holder["error"]

            assistant_msg = result_holder["msg"]
            usage_data = result_holder.get("usage")

            # extract_reasoning_artifact reads token counts from
            # final_response.usage (Anthropic output_tokens, OpenAI
            # reasoning_tokens via completion_tokens_details, Gemini
            # thoughts_token_count). The streaming path has no response
            # object, so wrap the usage dict in a SimpleNamespace that
            # exposes both top-level fields and the nested *_details shape.
            stub_final = _usage_stub(usage_data) if usage_data else None
            artifact = extract_reasoning_artifact(
                model=self.model,
                assembled_message=assistant_msg,
                final_response=stub_final,
                requested_effort=effort,
            )

            final_content = _final_answer(assistant_msg.content, context, self.model, 1)
            messages.append({"role": "assistant", "content": final_content})

            return AgentOutput(
                execution_id=context.execution_id,
                status=ExecutionStatus.COMPLETED,
                started_at=started_at,
                completed_at=datetime.now(),
                content=final_content,
                messages=messages,
                usage=usage_data,
                reasoning_artifact=artifact,
                reasoning_requested=reasoning_was_requested,
            )

        except GeneratorExit:
            # Already signaled abort above; let the generator-protocol
            # exception propagate unchanged so Python finalizes correctly.
            raise
        except Exception as e:
            logger.error("Agent streaming failed: %s", e, exc_info=True)
            return AgentOutput(
                execution_id=context.execution_id,
                status=ExecutionStatus.FAILED,
                started_at=started_at,
                completed_at=datetime.now(),
                error=redact(str(e)),
                messages=messages,
                reasoning_requested=reasoning_was_requested,
            )
        finally:
            # Ensure the underlying HTTP stream isn't leaked on any error
            # path. accumulate_stream calls close() on abort but not on
            # generic exceptions; this guard covers both.
            if response is not None and hasattr(response, "close"):
                try:
                    response.close()
                except Exception:
                    logger.debug("stream close failed", exc_info=True)
            if worker is not None and worker.is_alive():
                worker.join(timeout=5)

    def astream(
        self,
        input: str | list[dict[str, Any]],
        session: AgentSession | None = None,
        context: ExecutionContext | None = None,
    ) -> AsyncGenerator[str]:
        """Async stream the agent's response, yielding content chunks.

        A ``provider_keys_scope`` open when this is called stays in force for
        the whole iteration (``agentic.llm.provider_keys.scope_iterator``).
        See :meth:`_astream` for the stream's contract.
        """
        return scope_iterator(self._astream(input, session, context))

    async def _astream(
        self,
        input: str | list[dict[str, Any]],
        session: AgentSession | None = None,
        context: ExecutionContext | None = None,
    ) -> AsyncGenerator[str]:
        """Async stream the agent's response, yielding content chunks.

        The chunks follow the final-answer rule
        (``agentic.llm.clean_final_answer``), as in ``run()``: a trailing
        end-of-turn token or tool-call markup is never yielded, and when the
        answer is withheld ``final_answer_withheld`` is emitted on the
        context (text before the markup may have been yielded).

        Note: astream() does not surface AgentOutput. Use stream() if you need
        the reasoning artifact.
        """
        # Create execution context if not provided
        if context is None:
            context = ExecutionContext(
                session_id=session.session_id if session else None,
            )

        messages = self._build_messages(input, session)

        # Call LLM with streaming (async)
        # Note: acompletion with stream=True returns async generator directly
        response = await litellm.acompletion(
            model=self.model,
            messages=messages,
            stream=True,
            num_retries=3,
            **_llm_timeout_kwargs(stream=True),
            **sampling_call_kwargs(self.model, self.temperature, None),
            **({"max_tokens": self.max_tokens} if self.max_tokens is not None else {}),
            **api_key_kwargs(self.model, self.api_key),
        )

        # Yield chunks as they arrive, under the final-answer rule (as in
        # run()): a trailing end-of-turn token or tool-call markup is never
        # yielded.
        shown: list[str] = []
        answer_filter = StreamingAnswerFilter(shown.append)
        content_chars = 0
        async for chunk in response:
            if chunk.choices and chunk.choices[0].delta.content:
                delta = chunk.choices[0].delta.content
                content_chars += len(delta)
                answer_filter.feed(delta)
                if shown:
                    text = "".join(shown)
                    shown.clear()
                    yield text
        answer_filter.finish()
        if shown:
            yield "".join(shown)
        if answer_filter.withheld:
            _report_answer_withheld(context, self.model, 1, content_chars)

    def _execute_single_tool(
        self, tc, tools, context, step, tool_rules=None, hooks=None
    ):
        """Execute a single tool call. Returns (result_str, ToolCallRecord).

        Thread-safe: only reads from `tools` dict and `tc` (both immutable
        during execution). `context.emit_event()` is GIL-protected.
        """
        tool_name = tc.function.name
        arguments_str = tc.function.arguments
        # Why the arguments did not parse, for the argument check below.
        invalid_json: str | None = None
        try:
            arguments = json.loads(arguments_str) if arguments_str else {}
        except json.JSONDecodeError as decode_error:
            arguments = {}
            invalid_json = str(decode_error)

        context.emit_event(
            {
                "type": "tool_call",
                "step": step,
                "tool_name": tool_name,
                "arguments": arguments,
                "call_id": tc.id,
            }
        )

        tool_start = time.monotonic()
        tool_def = tools.get(tool_name) if tools else None

        # === Pre-execution pipeline ===
        if tool_def:
            # Step 1: The tool's own input validation (validate_input)
            valid, validation_msg = tool_def.validate_input(arguments)
            if not valid:
                result = f"Error: Input validation failed — {validation_msg}"
                tool_duration_ms = int((time.monotonic() - tool_start) * 1000)
                return self._finish_tool(
                    result,
                    tool_def,
                    tool_name,
                    arguments,
                    step,
                    context,
                    tc,
                    tool_duration_ms,
                )

            # Step 2: Evaluate runtime rules
            if tool_rules:
                rules_for_tool = tool_rules.get(tool_name, [])
                if rules_for_tool:
                    from agentic.agent.rules import evaluate_rules

                    allowed, reason = evaluate_rules(arguments, rules_for_tool)
                    if not allowed:
                        result = f"Error: Blocked by rule — {reason}"
                        tool_duration_ms = int((time.monotonic() - tool_start) * 1000)
                        return self._finish_tool(
                            result,
                            tool_def,
                            tool_name,
                            arguments,
                            step,
                            context,
                            tc,
                            tool_duration_ms,
                        )

            # Step 3: Run PreToolUse hooks
            if hooks:
                from agentic.agent.hooks import run_hooks

                pre_result = run_hooks(
                    "PreToolUse", tool_name, arguments, None, hooks, context=context
                )
                _emit_hook_executions(context, pre_result)
                if pre_result.blocked:
                    result = (
                        f"Error: Blocked by hook — "
                        f"{pre_result.message or 'PreToolUse hook denied'}"
                    )
                    tool_duration_ms = int((time.monotonic() - tool_start) * 1000)
                    return self._finish_tool(
                        result,
                        tool_def,
                        tool_name,
                        arguments,
                        step,
                        context,
                        tc,
                        tool_duration_ms,
                    )
                if pre_result.modified_input is not None:
                    arguments = pre_result.modified_input
                    invalid_json = None

            # Step 4: Check the arguments the tool will receive against its
            # schema (``check_arguments``). After the hooks, so a key a hook
            # fills in counts. A call that cannot be what the tool expects
            # (invalid JSON, a required key missing, no known key at all) is
            # answered with the valid parameter names instead of running the
            # tool, which a permissive tool would answer with the same
            # unhelpful result every time. AGENT_TOOL_ARGUMENT_CHECK=false
            # turns this off.
            # Because it runs after the hooks, an approval hook may ask a
            # person to approve a call that is then refused here, and the
            # approved tool does not run. That order is deliberate: checking
            # first would refuse calls a hook's modified_input would repair.
            if argument_check_enabled():
                schema = tool_def.input_schema
                # Invalid JSON is refused only when the schema requires a
                # key: an all-optional tool runs with {} as it did before.
                required = schema.get("required") if isinstance(schema, dict) else None
                required_keys = (
                    [k for k in required if isinstance(k, str)]
                    if isinstance(required, list)
                    else []
                )
                if invalid_json is not None and required_keys:
                    names = parameter_names(schema) or ", ".join(
                        f"{name} (required)" for name in required_keys
                    )
                    problem = (
                        f"Error: the arguments are not valid JSON ({invalid_json}). "
                        f"Send a JSON object with: {names}."
                    )
                else:
                    problem = check_arguments(tool_def.input_schema, arguments)
                    if problem is not None:
                        problem = f"Error: Input validation failed — {problem}"
                if problem is not None:
                    tool_duration_ms = int((time.monotonic() - tool_start) * 1000)
                    return self._finish_tool(
                        problem,
                        tool_def,
                        tool_name,
                        arguments,
                        step,
                        context,
                        tc,
                        tool_duration_ms,
                    )

        # === OnDelegation hook for DelegateTool ===
        if hooks and tool_def:
            from agentic.agent.tools import DelegateTool as _DelegateTool

            if isinstance(tool_def, _DelegateTool):
                from agentic.agent.hooks import run_hooks as _run_hooks_delegation

                delegation_result = _run_hooks_delegation(
                    "OnDelegation", tool_name, arguments, None, hooks, context=context
                )
                _emit_hook_executions(context, delegation_result)
                if delegation_result.blocked:
                    result = f"Delegation blocked: {delegation_result.message}"
                    tool_duration_ms = int((time.monotonic() - tool_start) * 1000)
                    return self._finish_tool(
                        result,
                        tool_def,
                        tool_name,
                        arguments,
                        step,
                        context,
                        tc,
                        tool_duration_ms,
                    )

        # === Execute the tool ===
        if tool_def:
            try:
                result = tool_def.execute(arguments, context)
            except Exception as tool_err:
                # A tool whose model call was refused on the run's
                # provider_keys_scope key, for a provider the scope covers,
                # fails the run, as the loop's own model call does. Any other
                # error (another key's rejection, a custom tool's 403) stays
                # a tool result.
                if is_caller_key_rejection(tool_err):
                    raise
                result = f"Error: {tool_err}"
            # A tool's result, its error above included, may quote a key of
            # the run's provider_keys_scope (an embedding call's provider
            # error, say). It goes to the model, to events and to the host's
            # records. Text parts of a multimodal result are redacted too.
            result = redact(result)
        else:
            result = f"Error: Unknown tool '{tool_name}'"
        tool_duration_ms = int((time.monotonic() - tool_start) * 1000)

        # === Post-execution: Run PostToolUse hooks ===
        if hooks and tool_def:
            from agentic.agent.hooks import run_hooks

            post_result = run_hooks(
                "PostToolUse", tool_name, arguments, result, hooks, context=context
            )
            _emit_hook_executions(context, post_result)
            if post_result.modified_output is not None:
                result = redact(post_result.modified_output)

        # Safety cap on result size (skip for multimodal list results)
        if (
            tool_def
            and tool_def.max_result_chars is not None
            and isinstance(result, str)
            and len(result) > tool_def.max_result_chars
        ):
            original_len = len(result)
            result = (
                result[: tool_def.max_result_chars]
                + f"\n\n[Truncated: {original_len} chars total]"
            )

        record = ToolCallRecord(
            step=step,
            tool_name=tool_name,
            arguments=arguments,
            result=result,
            duration_ms=tool_duration_ms,
        )

        # Build result diagnostics for debugging
        if isinstance(result, list):
            block_types = [
                b.get("type", "unknown") for b in result if isinstance(b, dict)
            ]
            result_meta = {
                "result_type": "multimodal",
                "block_count": len(result),
                "block_types": block_types,
            }
        else:
            result_meta = {
                "result_type": "text",
                "char_count": len(result) if isinstance(result, str) else 0,
            }

        context.emit_event(
            {
                "type": "tool_result",
                "step": step,
                "tool_name": tool_name,
                "call_id": tc.id,
                "result_preview": (
                    result[:200] if isinstance(result, str) else "[multimodal content]"
                )
                if result
                else "",
                "result_meta": result_meta,
                "duration_ms": tool_duration_ms,
            }
        )

        return result, record

    def _finish_tool(
        self,
        result,
        tool_def,
        tool_name,
        arguments,
        step,
        context,
        tc,
        tool_duration_ms,
    ):
        """Build ToolCallRecord and emit tool_result event for early returns."""
        record = ToolCallRecord(
            step=step,
            tool_name=tool_name,
            arguments=arguments,
            result=result,
            duration_ms=tool_duration_ms,
        )
        context.emit_event(
            {
                "type": "tool_result",
                "step": step,
                "tool_name": tool_name,
                "call_id": tc.id,
                "result_preview": (
                    result[:200] if isinstance(result, str) else "[multimodal content]"
                )
                if result
                else "",
                "duration_ms": tool_duration_ms,
            }
        )
        return result, record

    @staticmethod
    def _extract_usage(response) -> dict[str, int] | None:
        """Extract usage info from a litellm response, including extended token details.

        Reasoning-model token accounting differs by API surface:
          - Chat Completions (o1, o3, gpt-5 family): reasoning_tokens lives on
            `usage.completion_tokens_details.reasoning_tokens`.
          - Responses API: it lives on `usage.output_tokens_details.reasoning_tokens`.
          - Some providers return either as a dict (not a Pydantic object), so
            we read it both ways.
        """
        if not response.usage:
            return None

        def _get(obj: Any, key: str) -> Any:
            # Tolerate both Pydantic-like and plain dict shapes.
            if obj is None:
                return None
            if isinstance(obj, dict):
                return obj.get(key)
            return getattr(obj, key, None)

        usage_obj = response.usage
        usage = {
            "prompt_tokens": _get(usage_obj, "prompt_tokens"),
            "completion_tokens": _get(usage_obj, "completion_tokens"),
            "total_tokens": _get(usage_obj, "total_tokens"),
        }
        # Some providers don't populate completion_tokens; fall back to
        # output_tokens (Responses API name).
        if usage["completion_tokens"] is None:
            usage["completion_tokens"] = _get(usage_obj, "output_tokens")
        if usage["prompt_tokens"] is None:
            usage["prompt_tokens"] = _get(usage_obj, "input_tokens")

        # Reasoning details — try both Chat Completions and Responses API names.
        for details_key in ("completion_tokens_details", "output_tokens_details"):
            details = _get(usage_obj, details_key)
            reasoning = _get(details, "reasoning_tokens")
            if reasoning is not None:
                usage["reasoning_tokens"] = reasoning
                break

        # Prompt cache details — Chat Completions = prompt_tokens_details,
        # Responses API = input_tokens_details. cache_creation_tokens (cache
        # writes) is reported only by providers with explicit breakpoints.
        for details_key in ("prompt_tokens_details", "input_tokens_details"):
            details = _get(usage_obj, details_key)
            cached = _get(details, "cached_tokens")
            if cached is not None:
                usage["cached_tokens"] = cached
                break
        for details_key in ("prompt_tokens_details", "input_tokens_details"):
            written = _get(_get(usage_obj, details_key), "cache_creation_tokens")
            if written is not None:
                usage["cache_creation_tokens"] = written
                break

        # Drop any leftover None values so downstream code can treat keys as
        # presence-or-absence (matches the prior contract).
        return {k: v for k, v in usage.items() if v is not None}

    def _build_messages(
        self,
        input: str | list[dict[str, Any]],
        session: AgentSession | None,
    ) -> list[dict[str, Any]]:
        """
        Build the messages list for the LLM call.

        Args:
            input: User input (string or message list)
            session: Optional session for history

        Returns:
            List of message dicts in OpenAI format
        """
        messages: list[dict[str, Any]] = []

        # Add system message if provided
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})

        # Add session history if provided
        if session:
            history = session.get_messages(include_system=False)
            messages.extend(self._replayable_history(history))

        # Add current input
        if isinstance(input, str):
            messages.append({"role": "user", "content": input})
        elif isinstance(input, list):
            messages.extend(self._replayable_history(input))

        return messages

    def _replayable_history(
        self, history: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Earlier runs' messages as this run may replay them, whether they
        come from a session or are passed in as list input (a caller chaining
        one run's ``AgentOutput.messages`` into the next).

        Reasoning goes back only to the provider that produced it: another
        provider cannot verify it, and LiteLLM turns some of it into malformed
        input. OpenAI reasoning items never cross runs at all — the Responses
        API discards reasoning from turns before the latest user message, and
        encrypted content is bound to the organization that produced it, so
        replaying one can only cost a rejected request. OpenRouter reasoning
        details are likewise replayed within a run only. A provider LiteLLM
        cannot resolve keeps everything else, as at a fallback.
        """
        target = _provider_of(self.model)
        replayable = []
        for message in history:
            if message.get("role") == "assistant":
                produced_by = (message.get("reasoning") or {}).get("provider")
                if (
                    target is not None
                    and produced_by is not None
                    and produced_by != target
                ):
                    message = drop_reasoning_replay_fields(message)
                else:
                    message = {
                        k: v
                        for k, v in message.items()
                        if k not in ("reasoning_items", "reasoning_details")
                    }
            replayable.append(message)
        return replayable

    def __repr__(self) -> str:
        """Return a string representation of the agent."""
        name_part = f", name={self.name!r}" if self.name else ""
        return f"Agent(model={self.model!r}{name_part})"
