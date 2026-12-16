"""Context compaction — summarize conversation history when context is full."""

from __future__ import annotations

import base64
import binascii
import json
import logging
import math
import os
import re
import struct
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import litellm
from litellm import get_llm_provider, get_model_info
from litellm.llms.anthropic.chat.transformation import AnthropicConfig

from agentic.agent.cache import add_cache_breakpoints
from agentic.agent.model_registry import resolve_context_window
from agentic.agent.normalization import normalize_messages
from agentic.llm.retired_models import resolve as resolve_retired
from agentic.llm.routing import _quiet_litellm, api_key_kwargs
from agentic.llm.setup import PROVIDER_MAX_REQUEST_BYTES

logger = logging.getLogger(__name__)

CHARS_PER_TOKEN = 4

_SUMMARY_MAX_TOKENS = 8000

# With reasoning on, thinking shares `max_tokens` with the summary, so the
# call asks for up to this much — never past the window's safety margin (see
# `_summary_max_tokens`).
_SUMMARY_WITH_REASONING_MAX_TOKENS = 16000

# Compaction is a normal provider call on the same model as the real one, so it
# gets the same retry budget (see `Agent._run` — `num_retries: 3`). Without it a
# transient 529 is a hard compaction failure on the exact path that exists to
# rescue an over-long context.
_COMPACTION_NUM_RETRIES = 3
# litellm's `request_timeout` default is 6000.0s, so an unbounded compaction
# call can block the agent for 100 minutes. Generous enough for a full-context
# summarization (the prompt is large, but the output is capped at 8k).
_COMPACTION_TIMEOUT_SECONDS = 600.0

# Whitespace inside the angle brackets is tolerated throughout: models emit
# `<summary >` and `< analysis >` often enough that a strict pattern turns an
# ordinary formatting wobble into a compaction failure (`<summary >` used to
# yield "" — no progress, forever) or a scratchpad leak (`< analysis >` used to
# fall through to the whole-text fallback).
# All four tag matchers accept an optional attribute list (`\b[^>]*`): a model
# that emits `<analysis confidence="low">` or `<summary lang="de">` is ordinary
# output, and a bare-tag regex silently fails to match it — for the analysis
# tag that means the scratchpad is never stripped and leaks into the summary,
# the exact class of failure this guard exists to prevent. `\b` keeps it from
# matching `<analysistext>`.
_SUMMARY_RE = re.compile(
    r"<\s*summary\b[^>]*>(.*?)<\s*/\s*summary\s*>", re.DOTALL | re.IGNORECASE
)
_SUMMARY_OPEN_RE = re.compile(r"<\s*summary\b[^>]*>", re.IGNORECASE)
_ANALYSIS_OPEN_RE = re.compile(r"<\s*analysis\b[^>]*>", re.IGNORECASE)
_ANALYSIS_BLOCK_RE = re.compile(
    r"<\s*analysis\b[^>]*>.*?<\s*/\s*analysis\s*>", re.DOTALL | re.IGNORECASE
)

# finish_reason values that mean the model was cut off mid-output.
_TRUNCATED_FINISH_REASONS = {"length", "max_tokens"}

COMPACTION_INSTRUCTION = """Your task is to create a detailed summary of the conversation so far, paying close attention to the user's explicit requests and your previous actions. This summary will replace the full conversation history, so it must capture every fact, decision, and piece of context needed to continue the work without loss — whatever the domain (research, data analysis, writing, legal analysis, software, operations, etc.).

Before your final summary, wrap your analysis in <analysis> tags. In your analysis:
1. Chronologically analyze each message and section. For each, identify:
   - The user's explicit requests and intents
   - Your approach to addressing them
   - Key decisions, concepts, methods, and domain-specific details
   - Specific identifiers and content: file names, document/record IDs, URLs, source titles, citations, data values, function signatures, exact quotes, edits made
2. Double-check for accuracy and completeness.

Your summary must include these sections:
1. Primary Request and Intent: all of the user's explicit requests and intents, in detail.
2. Key Concepts: the important concepts, methods, technologies, and domain knowledge involved.
3. Materials, Sources, and Findings: specific files, documents, retrieved sources, tool results, citations, and data examined or produced — with their identifiers and the exact content that matters (quotes, values, snippets), plus why each is important.
4. Problem Solving: problems solved and any ongoing troubleshooting.
5. Pending Tasks: tasks you have explicitly been asked to work on.
6. Current Work: precisely what was being worked on immediately before this summary, with exact identifiers and content from the most recent messages.
7. Optional Next Step: the next step, ONLY if directly in line with the user's explicit request and the work in progress. If the last task concluded, list a next step only if explicitly requested; do not drift into tangential work.
8. If there is a next step, include direct verbatim quotes from the most recent messages showing exactly what you were working on and where you left off, to prevent drift.

Output your analysis in <analysis> tags, then the summary in <summary> tags."""

CONTINUATION_NUDGE = (
    "You are mid-task — the above is a summary of work already in progress, not a "
    "new request. Do not acknowledge, greet, or recap the summary. Continue the "
    "task exactly where you left off, taking the next action directly."
)


def _strip_analysis(text: str) -> str:
    """Return ``text`` with the ``<analysis>`` scratchpad removed.

    The COMPACTION_INSTRUCTION above *tells* the model to wrap its output in
    ``<summary>`` tags, so a model restating that plan mid-analysis ("2. I will
    now wrap the result in <summary> tags as instructed") is ordinary output,
    not an exotic shape. Searching the raw text for the literal tag treats that
    mention as the start of the summary and drags the analysis tail — which for
    these agents carries confidence hedges the user must never see — into the
    conversation history.

    Closed ``<analysis>...</analysis>`` spans are removed outright. An *unclosed*
    opening tag means the model was cut off mid-scratchpad, so everything from
    that tag onward is scratchpad too and is dropped; without this, the
    truncated variant of the same shape defeats the guard entirely and installs
    the private scratchpad as the whole conversation history.
    """
    stripped = _ANALYSIS_BLOCK_RE.sub("", text)
    unclosed = _ANALYSIS_OPEN_RE.search(stripped)
    if unclosed:
        stripped = stripped[: unclosed.start()]
    return stripped


def _summary_started(text: str) -> bool:
    """Whether a real ``<summary>`` block opened outside the analysis scratchpad.

    Shared with ``_extract_summary`` so the finish_reason guard and the
    extraction path cannot disagree about what counts as a summary.
    """
    return bool(_SUMMARY_OPEN_RE.search(_strip_analysis(text)))


def _extract_summary(text: str | None) -> str:
    """Return the <summary>...</summary> content, or the whole text if untagged.

    If a closing </summary> tag is missing (e.g. output truncated by
    max_tokens) but an opening <summary> tag is present, return everything
    after the opening tag instead of falling back to the whole text — which
    would otherwise leak the <analysis> reasoning block into the summary.

    If there is no <summary> tag at all *and* an <analysis> block appears
    anywhere in the output, the model ran out of
    output budget before it ever started the summary. Returning the raw text
    there would install the model's internal scratchpad as the entire
    conversation history, so return "" — callers treat an empty summary as a
    compaction failure and keep the original messages. Genuinely untagged
    plain-text output still falls back to the whole text (intentional).

    The <analysis> check uses ``search``, not an anchored ``match``: models
    routinely emit a conversational preamble ("Okay, let me analyze...")
    before the tag, and an anchored check lets that shape through with the
    scratchpad attached.

    The summary is searched for only *outside* the analysis scratchpad — see
    ``_strip_analysis``. The final ``<analysis>`` check still runs against the
    raw text, so an analysis-only output is still reported as a failure.
    """
    if not text:
        return ""
    outside_analysis = _strip_analysis(text)
    m = _SUMMARY_RE.search(outside_analysis)
    if m:
        return m.group(1).strip()
    open_m = _SUMMARY_OPEN_RE.search(outside_analysis)
    if open_m:
        return outside_analysis[open_m.end() :].strip()
    if _ANALYSIS_OPEN_RE.search(text):
        return ""
    return text.strip()


# How images are counted. Providers price an image by its pixel dimensions, not
# by its byte size: Anthropic charges about width * height / 750 tokens and
# downscales anything larger than the model's maximum first; OpenAI's tiling
# and Gemini's fixed per-tile charge land in the same order for page-sized
# images. Measuring an inline base64 data URL by its length instead estimated a
# 300 KB page image at ~75,000 tokens: an agent whose knowledge-search tool
# returns page images was estimated at millions of tokens after two searches
# while the provider billed ~100k, and compaction then destroyed a context
# that fit. The byte size of inline images matters for a different limit, the
# provider's maximum request size; ``limit_inline_image_bytes`` enforces that.
#
# This is a provider-agnostic approximation. Once an image has been sent the
# loop counts it as the provider reported it (see ``anchored_token_count``),
# for as long as the history still lines up with that request. The
# approximation decides again for the whole history after a compaction, a
# truncation that dropped messages or a model switch, and when the provider
# reports no usage, until the next call reports usage; and it prices the
# difference when a sent image is replaced by the size guard.
#
# Pixels per token in the area formula (Anthropic's published figure).
IMAGE_PIXELS_PER_TOKEN = 750
# Floor: the flat charge of OpenAI's low-detail mode on its tile-based models.
# It is not the least any provider charges: the area formula above gives less
# for a small image (14 tokens for 100 x 100), and a provider that bills by
# area charges that. The floor errs high on purpose, so that a history of
# thumbnails is not counted as next to nothing.
IMAGE_TOKEN_FLOOR = 85
# Ceiling: the most one image costs at default settings on current
# high-resolution Claude models (2576 px on the long edge, ~3.75 MP); larger
# images are downscaled to it. Earlier models cap at ~1,600.
IMAGE_TOKEN_CEILING = 4784
# When the dimensions cannot be read (remote URL, unknown format, corrupt
# header): the cap on earlier Claude models, which a page-sized image reaches.
IMAGE_TOKEN_ESTIMATE = 1600

# A JPEG's frame header can sit behind metadata segments (EXIF, ICC profiles,
# thumbnails), so it is scanned for, decoding the payload progressively but
# never more than this many bytes. Anything further in counts as unreadable.
_JPEG_SCAN_LIMIT = 1 << 20
_JPEG_SCAN_START = 4096
# Enough leading bytes for the PNG, GIF and WebP headers.
_HEADER_BYTES = 32
# SOF markers carry the frame size; C4 (DHT), C8 (JPG) and CC (DAC) do not.
_JPEG_SOF_MARKERS = frozenset(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}


def _decode_prefix(payload: str, n_bytes: int) -> bytes:
    """The first ``n_bytes`` (or fewer, at the end) of a base64 payload,
    decoding only the characters that encode them."""
    chars = -(-n_bytes // 3) * 4
    chunk = payload[:chars]
    chunk = chunk[: len(chunk) // 4 * 4]
    return base64.b64decode(chunk)


def _jpeg_frame_size(data: bytes) -> tuple[int, int] | None | bool:
    """Scan JPEG segments for the frame header. ``(width, height)``, ``None``
    when the stream has no readable frame header, or ``True`` when ``data``
    ends before one was reached and more bytes are needed."""
    i = 2
    while True:
        if i + 4 > len(data):
            return True
        if data[i] != 0xFF:
            return None
        marker = data[i + 1]
        if marker == 0xFF:  # fill byte
            i += 1
            continue
        if marker == 0x01 or 0xD0 <= marker <= 0xD7:  # standalone markers
            i += 2
            continue
        if marker in (0xD9, 0xDA):  # end of image / start of scan: no frame
            return None
        length = struct.unpack(">H", data[i + 2 : i + 4])[0]
        if length < 2:
            return None
        if marker in _JPEG_SOF_MARKERS:
            if i + 9 > len(data):
                return True
            height, width = struct.unpack(">HH", data[i + 5 : i + 9])
            return (width, height) if width and height else None
        i += 2 + length


def _jpeg_dimensions(payload: str) -> tuple[int, int] | None:
    size = _JPEG_SCAN_START
    while True:
        data = _decode_prefix(payload, size)
        found = _jpeg_frame_size(data)
        if found is not True:
            return found
        if len(data) < size or size >= _JPEG_SCAN_LIMIT:
            return None  # payload exhausted, or the frame is past the cap
        size = min(size * 4, _JPEG_SCAN_LIMIT)


def _header_dimensions(data: bytes) -> tuple[int, int] | None:
    """Width and height from a PNG, GIF or WebP header, or None."""
    if data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR":
        if len(data) >= 24:
            return struct.unpack(">II", data[16:24])
        return None
    if data[:6] in (b"GIF87a", b"GIF89a") and len(data) >= 10:
        return struct.unpack("<HH", data[6:10])
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP" and len(data) >= 30:
        chunk = data[12:16]
        if chunk == b"VP8 " and data[23:26] == b"\x9d\x01\x2a":
            width, height = struct.unpack("<HH", data[26:30])
            return width & 0x3FFF, height & 0x3FFF
        if chunk == b"VP8L" and data[20] == 0x2F:
            bits = struct.unpack("<I", data[21:25])[0]
            return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
        if chunk == b"VP8X":
            return (
                int.from_bytes(data[24:27], "little") + 1,
                int.from_bytes(data[27:30], "little") + 1,
            )
    return None


def _image_dimensions(url: str) -> tuple[int, int] | None:
    """``(width, height)`` of a base64 data-URL image (PNG, JPEG, GIF, WebP),
    read from its header; None for a remote URL, another format, or a header
    that is truncated or corrupt.

    Only the leading bytes are decoded: a few dozen for PNG, GIF and WebP; for
    JPEG, progressively more until the frame header is found, up to
    ``_JPEG_SCAN_LIMIT``.
    """
    if not url.startswith("data:"):
        return None
    meta, _, payload = url.partition(",")
    if ";base64" not in meta or not payload:
        return None
    try:
        head = _decode_prefix(payload, _HEADER_BYTES)
        if head[:2] == b"\xff\xd8":
            dims = _jpeg_dimensions(payload)
        else:
            dims = _header_dimensions(head)
    except (binascii.Error, ValueError, struct.error):
        return None
    if not dims or dims[0] <= 0 or dims[1] <= 0:
        return None
    return dims


def _image_tokens(item: dict[str, Any]) -> int:
    """Token estimate for one image block: from its pixel area when the
    dimensions can be read, clamped to [IMAGE_TOKEN_FLOOR,
    IMAGE_TOKEN_CEILING]; IMAGE_TOKEN_ESTIMATE otherwise."""
    dims = _image_dimensions(_image_url_of(item))
    if dims is None:
        return IMAGE_TOKEN_ESTIMATE
    tokens = math.ceil(dims[0] * dims[1] / IMAGE_PIXELS_PER_TOKEN)
    return max(IMAGE_TOKEN_FLOOR, min(IMAGE_TOKEN_CEILING, tokens))


def _is_image_block(item: Any) -> bool:
    return isinstance(item, dict) and item.get("type") == "image_url"


def _image_url_of(item: dict[str, Any]) -> str:
    url = item.get("image_url")
    if isinstance(url, dict):
        url = url.get("url", "")
    return str(url or "")


def _block_char_len(item: Any) -> int:
    """Measured size of one multimodal content block, in characters.

    Text is measured by its length. An image counts as the tokens its pixel
    dimensions cost (``_image_tokens``; expressed in characters, so it
    composes with the ``chars // CHARS_PER_TOKEN`` estimate), never by the
    size of its encoding: see ``IMAGE_PIXELS_PER_TOKEN``.

    Unrecognized block types are measured rather than counted as 0: a
    provider-specific block (``tool_result``, ``document``, ...) carrying
    megabytes of content must not be invisible to the budget.
    """
    if not isinstance(item, dict):
        return len(str(item))
    kind = item.get("type")
    if kind == "text":
        return len(item.get("text", ""))
    if kind == "image_url":
        return _image_tokens(item) * CHARS_PER_TOKEN
    return len(str(item))


def _content_char_len(content: Any) -> int:
    """Return approximate character length of a message content field.

    Handles both ``str`` content and multimodal ``list[dict]`` content blocks
    (e.g. ``[{"type": "text", "text": "..."}, {"type": "image_url", ...}]``).
    """
    if isinstance(content, str):
        return len(content)
    if isinstance(content, list):
        return sum(_block_char_len(item) for item in content)
    return len(str(content)) if content else 0


def _tool_calls_char_len(msg: dict[str, Any]) -> int:
    """Approximate character length of a message's ``tool_calls`` payload.

    Assistant tool-call messages routinely carry ``content=None`` and put the
    entire payload in ``tool_calls[].function.arguments``. Counting only
    ``content`` measured such a message at 0 tokens no matter how large it
    was, which made ``truncate_messages``' "did we get under target"
    postcondition unenforceable: it would report success having shrunk
    nothing, and the identical oversized request would be re-sent.
    """
    calls = msg.get("tool_calls")
    if not isinstance(calls, list):
        return 0
    total = 0
    for tc in calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function")
        if not isinstance(fn, dict):
            continue
        total += len(str(fn.get("name") or ""))
        total += len(str(fn.get("arguments") or ""))
    return total


def _message_char_len(msg: dict[str, Any]) -> int:
    """Total measured size of a message: content plus any tool-call payload."""
    return _content_char_len(msg.get("content", "") or "") + _tool_calls_char_len(msg)


def estimate_token_count(messages: list[dict[str, Any]]) -> int:
    """Rough estimate of token count for a message list."""
    total_chars = sum(_message_char_len(m) for m in messages)
    return total_chars // CHARS_PER_TOKEN


def _request_view(message: dict[str, Any]) -> tuple[Any, ...]:
    """What the provider sees of a message, for comparing requests."""
    return (
        message.get("role"),
        message.get("content"),
        message.get("tool_calls"),
        message.get("tool_call_id"),
        message.get("name"),
    )


def _request_slot(message: dict[str, Any]) -> tuple[Any, ...]:
    """A message's place in a request: everything the provider sees of it but
    its content. Two requests whose messages agree on this, one by one, differ
    only by content rewritten in place."""
    return (
        message.get("role"),
        message.get("tool_calls"),
        message.get("tool_call_id"),
        message.get("name"),
    )


@dataclass(frozen=True)
class UsageAnchor:
    """A request a model call was sent, and what the provider reported for it.

    ``prompt_tokens`` is what the provider counted for ``messages`` (plus the
    tool schemas, which the heuristic never sees). ``completion_tokens`` is
    what it counted for the reply now appended to the history, or None when it
    reported no completion count; the reply is then estimated like any other
    message. Both are exact for the provider at hand, images included,
    whatever its pricing.
    """

    messages: tuple[dict[str, Any], ...]
    prompt_tokens: int
    completion_tokens: int | None
    model: str

    def token_count(
        self,
        messages: list[dict[str, Any]],
        model: str,
        estimate: Callable[[list[dict[str, Any]]], int] | None = None,
    ) -> int | None:
        """Context size of ``messages`` counted from this anchor, or None when
        the anchor does not describe them.

        The anchor describes ``messages`` while they are the anchored request,
        then its reply, then whatever was appended since, on the same
        ``model``. The request counts as the provider reported it, the reply
        too (estimated when no completion count was reported), and the
        appended messages are estimated with ``estimate`` (default
        ``estimate_token_count``).

        The request need not be unchanged. The loop sends a list it derives
        from the stored history on every step, so a message can differ from
        the one that was sent: pruning replaced an old tool result, the image
        guard replaced an image, or the reverse, the request went out pruned
        and the history still holds the full result. As long as every message
        keeps its place (same role, tool calls and tool-call id, only the
        content differs) the reported count is adjusted by the estimated
        difference: minus what the rewritten messages were estimated at when
        sent, plus what they are estimated at now. When the estimate of the
        whole request is above what the provider reported for it, the amount
        taken off is scaled down in proportion, so the adjustment never
        removes more than the provider counted for those messages.

        None, and the caller falls back to the plain estimate, when the model
        differs (another tokenizer, another price for images), when no reply
        follows the request, or when the messages no longer line up with the
        request one for one, as after compaction or a truncation that dropped
        messages.
        """
        estimate = estimate or estimate_token_count
        n = len(self.messages)
        if model != self.model or len(messages) <= n:
            return None
        reply = messages[n]
        if reply.get("role") != "assistant":
            return None
        was: list[dict[str, Any]] = []
        now: list[dict[str, Any]] = []
        for sent, current in zip(self.messages, messages[:n], strict=True):
            if sent is current or _request_view(sent) == _request_view(current):
                continue
            if _request_slot(sent) != _request_slot(current):
                return None
            was.append(sent)
            now.append(current)
        total = self.prompt_tokens
        if was:
            was_tokens = estimate(was)
            sent_tokens = estimate(list(self.messages))
            if sent_tokens > self.prompt_tokens:
                was_tokens = was_tokens * self.prompt_tokens // sent_tokens
            # Never take off more for the old messages than the least the
            # provider can have charged for them: their text as estimated,
            # plus the documented floor for each image. The estimate of an
            # image can be far above its price (a large page the provider
            # downscales), and an undercount is the unsafe direction for a
            # context guard; the next call re-anchors.
            was_tokens = min(
                was_tokens,
                estimate(_without_images(was)) + IMAGE_TOKEN_FLOOR * image_count(was),
            )
            total += estimate(now) - was_tokens
        if self.completion_tokens is not None:
            total += self.completion_tokens
        else:
            total += estimate([reply])
        return total + estimate(list(messages[n + 1 :]))


def _without_images(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``messages`` with every image block dropped."""
    return [
        (
            {**m, "content": [i for i in m["content"] if not _is_image_block(i)]}
            if isinstance(m.get("content"), list)
            else m
        )
        for m in messages
    ]


def usage_anchor(
    messages: list[dict[str, Any]], usage: dict[str, Any] | None, model: str
) -> UsageAnchor | None:
    """An anchor for the request ``messages`` sent to ``model``, from the
    usage the provider reported for it; None when it reported none.

    A usage without a positive ``completion_tokens`` still anchors the
    request: the reply is then estimated (see ``UsageAnchor``).
    """
    prompt = int((usage or {}).get("prompt_tokens") or 0)
    if prompt <= 0:
        return None
    completion = int((usage or {}).get("completion_tokens") or 0)
    return UsageAnchor(
        tuple(messages), prompt, completion if completion > 0 else None, model
    )


def anchored_token_count(
    messages: list[dict[str, Any]], anchor: UsageAnchor | None, model: str
) -> int:
    """Context size of ``messages``, anchored to the provider's last report.

    When ``anchor`` describes ``messages`` (see ``UsageAnchor.token_count``),
    everything already sent is counted as the provider priced it
    (``prompt_tokens`` plus the reply's ``completion_tokens``), adjusted by
    the estimated difference for any message rewritten in place since, and
    only the messages appended since are estimated with
    ``estimate_token_count``. Otherwise (no anchor, no usage reported, a
    different model, a history that no longer lines up with the request, as
    after compaction) it is ``estimate_token_count(messages)``.
    """
    counted = anchor.token_count(messages, model) if anchor is not None else None
    return estimate_token_count(messages) if counted is None else counted


def _task_index(
    messages: list[dict[str, Any]], task_message: dict[str, Any] | None
) -> int | None:
    """Index of the run's request in ``messages``, or None.

    The request is the user message that started the current run (see
    ``Agent.run``). It is matched on role and content rather than identity:
    ``normalize_messages`` rebuilds every dict, and bookkeeping keys differ
    between the stored and the normalized copy. The last match wins, so a
    question asked again in a later run maps to that run's copy.
    """
    if not task_message:
        return None
    content = task_message.get("content")
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if m.get("role") == "user" and m.get("content") == content:
            return i
    return None


# Byte budget for inline (data URL) images in one request. Providers refuse a
# request over their size limit whatever its token count, and the limit
# differs by provider and platform: the Claude API documents 128 MB for its
# Messages endpoint, 30 to 32 MB on most cloud platforms and 20 MB on Amazon
# Bedrock, each answered with a 413 ``request_too_large``
# (https://platform.claude.com/docs/en/api/overview). Inline images are what
# gets a request there, so they get their own budget. The default leaves room
# for the rest of the request under a 30 MB limit; it does not under a 20 MB
# one, where a lower setting is the right choice and the loop's retry after a
# refusal (``Agent``: half the image bytes, once) is the fallback.
# Overridable per process with ``AGENT_MAX_INLINE_IMAGE_BYTES``; 0 or less
# turns the guard off. A provider known to refuse smaller requests
# (``agentic.llm.setup.PROVIDER_MAX_REQUEST_BYTES``, or
# ``AGENT_PROVIDER_MAX_REQUEST_BYTES``) gets a lower budget per request, see
# ``request_image_byte_budget``.
DEFAULT_MAX_INLINE_IMAGE_BYTES = 20_000_000

# Cap on the number of images in one request, off by default. Providers limit
# the images a request may carry, and some apply stricter per-image limits
# above a count (the Claude API: 100 or 600 images per request depending on
# the model, and a lower per-image dimension limit in a request of more than
# 20: https://platform.claude.com/docs/en/build-with-claude/vision). Set per
# process with ``AGENT_MAX_IMAGES_PER_REQUEST``; 0 or less means no cap.
DEFAULT_MAX_IMAGES_PER_REQUEST = 0

# In place of every image the limits remove, whichever limit and whichever
# message: one text, so a message reads the same from one step to the next
# and the provider's prompt cache still matches it. It also steers the model:
# an image that did not fit is not shown by asking for the same again.
IMAGE_REMOVED_PLACEHOLDER = (
    "[image removed to keep the request within the provider's limits; to see "
    "it, narrow the search or ask for fewer pages]"
)


def _env_int(name: str, default: int) -> int:
    """An integer setting read from the environment.

    Read per call, not at import, so ``monkeypatch.setenv`` works in tests
    (same as ``AGENT_LLM_TIMEOUT_SECONDS``). A value that is not an integer is
    logged and ignored, so a bad setting cannot fail every run.
    """
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw.strip())
    except ValueError:
        logger.warning("Invalid %s=%r (not an integer); using %d", name, raw, default)
        return default


def max_inline_image_bytes() -> int:
    """The inline image byte budget: ``AGENT_MAX_INLINE_IMAGE_BYTES`` or the
    default. 0 or less means no budget."""
    return _env_int("AGENT_MAX_INLINE_IMAGE_BYTES", DEFAULT_MAX_INLINE_IMAGE_BYTES)


_bad_limit_entries_logged: set[str] = set()


def provider_max_request_bytes() -> dict[str, int]:
    """The request body limit per provider: ``PROVIDER_MAX_REQUEST_BYTES``
    (``agentic.llm.setup``) with ``AGENT_PROVIDER_MAX_REQUEST_BYTES`` over it.

    The setting is a comma-separated list of ``provider=bytes`` (litellm's
    provider name, e.g. ``bedrock=19000000``); 0 or less removes a provider's
    limit. Read per call, like the other settings here; an entry that does
    not parse is ignored, and logged the first time it is seen.
    """
    limits = dict(PROVIDER_MAX_REQUEST_BYTES)
    raw = os.getenv("AGENT_PROVIDER_MAX_REQUEST_BYTES") or ""
    for entry in filter(None, (e.strip() for e in raw.split(","))):
        provider, _, value = (part.strip() for part in entry.partition("="))
        try:
            limit = int(value)
        except ValueError:
            limit = None
        if not provider or limit is None:
            # Read on every request; one warning per bad entry is enough.
            if entry not in _bad_limit_entries_logged:
                _bad_limit_entries_logged.add(entry)
                logger.warning(
                    "Invalid AGENT_PROVIDER_MAX_REQUEST_BYTES entry %r "
                    "(expected provider=bytes); ignored",
                    entry,
                )
        elif limit > 0:
            limits[provider] = limit
        else:
            limits.pop(provider, None)
    return limits


def max_request_bytes(model: str) -> int | None:
    """The request body limit of ``model``'s provider
    (``provider_max_request_bytes``), or None for a provider without one, or
    a model litellm cannot resolve."""
    try:
        with _quiet_litellm():
            provider = get_llm_provider(model.replace("/responses/", "/", 1))[1]
    except Exception:
        return None
    return provider_max_request_bytes().get(provider)


def request_byte_room(
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> int | None:
    """What the request body limit of ``model``'s provider
    (``max_request_bytes``) leaves for inline images once the rest of the
    request (its text, tool calls and tool schemas, as JSON) is counted; at
    least 1 byte, so a request whose text alone fills the limit sheds every
    image it may. None for a provider without a limit."""
    limit = max_request_bytes(model)
    if limit is None:
        return None
    sent = json.dumps(
        {"messages": messages, "tools": tools}, ensure_ascii=False, default=str
    ).encode()
    return max(1, limit - (len(sent) - inline_image_bytes(messages)))


def request_image_byte_budget(
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> int | None:
    """The inline image byte budget for one request to ``model``.

    None for a provider without a request body limit: the configured budget
    (``max_inline_image_bytes()``) applies, as before. For a provider with
    one, the room it leaves (``request_byte_room``), at most the configured
    budget while that is on.
    """
    room = request_byte_room(model, messages, tools)
    if room is None:
        return None
    configured = max_inline_image_bytes()
    return min(room, configured) if configured > 0 else room


def max_images_per_request() -> int:
    """The cap on images in one request: ``AGENT_MAX_IMAGES_PER_REQUEST`` or
    the default, which is no cap. 0 or less means no cap."""
    return _env_int("AGENT_MAX_IMAGES_PER_REQUEST", DEFAULT_MAX_IMAGES_PER_REQUEST)


def _inline_image_len(item: Any) -> int:
    """Bytes an image block adds to the request: the data URL's length for an
    inline image, 0 for a remote URL (the provider fetches it) or a non-image."""
    if not _is_image_block(item):
        return 0
    url = _image_url_of(item)
    return len(url) if url.startswith("data:") else 0


def _message_inline_image_bytes(msg: dict[str, Any]) -> int:
    content = msg.get("content")
    if not isinstance(content, list):
        return 0
    return sum(_inline_image_len(item) for item in content)


def inline_image_bytes(messages: list[dict[str, Any]]) -> int:
    """Total size of the inline (data URL) images in ``messages``, in bytes."""
    return sum(_message_inline_image_bytes(m) for m in messages)


def image_count(messages: list[dict[str, Any]]) -> int:
    """Number of image blocks in ``messages``, inline and remote alike: a
    provider's limit on images per request counts both."""
    return sum(
        sum(1 for item in m["content"] if _is_image_block(item))
        for m in messages
        if isinstance(m.get("content"), list)
    )


def limit_inline_image_bytes(
    messages: list[dict[str, Any]],
    max_bytes: int | None = None,
    task_message: dict[str, Any] | None = None,
    max_images: int | None = None,
    hard_max_bytes: int | None = None,
) -> list[dict[str, Any]]:
    """Replace the oldest images with a placeholder until the request's
    inline image data fits ``max_bytes`` and its images number at most
    ``max_images``.

    ``max_bytes`` defaults to ``max_inline_image_bytes()`` and ``max_images``
    to ``max_images_per_request()``; 0 or less disables that limit. Each
    removed image becomes a short text block (``IMAGE_REMOVED_PLACEHOLDER``)
    in place, so text parts, citations, tool calls and tool results all stay
    where they were and every tool call stays answered.

    The byte budget counts and removes inline (data URL) images only: a remote
    image URL costs the request almost nothing. The image cap counts every
    image block, and removes remote ones too, because a provider's limit on
    images per request counts both.

    Not touched by those limits: system messages, the run's request
    (``task_message``, see ``_task_index``) and the newest turn, which holds
    the images the model has just retrieved: every user message after the
    last assistant message (the image messages of all of a step's tool
    calls), or the newest user message when there is none. If those
    alone exceed a limit the result is still over it; that is logged, and the
    request goes out as is.

    Images go turn by turn, the oldest turn first. Within a turn each
    message loses its last image first (a search returns its best match
    first), the messages of one turn taking turns, so every result of a step
    keeps its best pages. The order depends only on the messages, so on the
    next step, with less room, a message keeps a part of what it kept before
    and an image it did not show does not come back.

    ``hard_max_bytes`` is a limit the provider enforces on the request, as
    opposed to a budget of ours: a request over it is refused whatever it
    holds, so its images are never left over it. When the protected messages
    alone exceed it, the newest turn's images are replaced too, in the same
    order, then the run's request's.
    System messages are never touched. 0 or less, or None, means no such
    limit.

    The input is not mutated. When nothing has to change, the same list object
    is returned.
    """
    budget = max_inline_image_bytes() if max_bytes is None else max_bytes
    hard = hard_max_bytes if hard_max_bytes is not None and hard_max_bytes > 0 else 0
    if hard and (budget <= 0 or hard < budget):
        budget = hard
    cap = max_images_per_request() if max_images is None else max_images
    total = inline_image_bytes(messages) if budget > 0 else 0
    count = image_count(messages) if cap > 0 else 0
    if total <= max(budget, 0) and count <= max(cap, 0):
        return messages

    task_at = _task_index(messages, task_message)
    newest = [i for i in _newest_turn(messages) if i != task_at]
    protected = {i for i, m in enumerate(messages) if m.get("role") == "system"}
    protected.update(newest)
    if task_at is not None:
        protected.add(task_at)

    result = list(messages)
    copied: set[int] = set()

    def replace(i: int, j: int, text: str) -> None:
        if i not in copied:
            result[i] = {**messages[i], "content": list(messages[i]["content"])}
            copied.add(i)
        result[i]["content"][j] = {"type": "text", "text": text}

    unprotected = [i for i in range(len(messages)) if i not in protected]
    for i, j in _shed_order(messages, unprotected):
        if total <= max(budget, 0) and count <= max(cap, 0):
            break
        item = messages[i]["content"][j]
        size = _inline_image_len(item)
        if (size and total > max(budget, 0)) or count > max(cap, 0):
            replace(i, j, IMAGE_REMOVED_PLACEHOLDER)
            total -= size if budget > 0 else 0
            count -= 1 if cap > 0 else 0

    # Over a limit the provider enforces, the protected images go too: the
    # request could never be sent with them (see ``hard_max_bytes``).
    last = [] if task_at is None else _shed_order(messages, [task_at])
    for i, j in _shed_order(messages, newest) + last:
        if not hard or total <= hard:
            break
        size = _inline_image_len(messages[i]["content"][j])
        if size:
            replace(i, j, IMAGE_REMOVED_PLACEHOLDER)
            total -= size
            count -= 1 if cap > 0 else 0

    if total > max(budget, 0):
        logger.warning(
            "inline_image_budget_exceeded bytes=%d budget=%d: the remaining "
            "images are in protected messages (system, the run's request, the "
            "newest turn)",
            total,
            budget,
        )
    if count > max(cap, 0):
        logger.warning(
            "image_cap_exceeded images=%d cap=%d: the remaining images are in "
            "protected messages (system, the run's request, the newest "
            "turn)",
            count,
            cap,
        )
    return result if copied else messages


def _newest_turn(messages: list[dict[str, Any]]) -> list[int]:
    """Indices of the newest turn: the user messages after the last
    assistant message (a tool result's images come in one), or the newest
    user message when there is no assistant message or none after it."""
    last_assistant = max(
        (i for i, m in enumerate(messages) if m.get("role") == "assistant"),
        default=None,
    )
    if last_assistant is not None:
        turn = [
            i
            for i in range(last_assistant + 1, len(messages))
            if messages[i].get("role") == "user"
        ]
        if turn:
            return turn
    users = [i for i, m in enumerate(messages) if m.get("role") == "user"]
    return users[-1:]


def _shed_order(
    messages: list[dict[str, Any]], indices: list[int]
) -> list[tuple[int, int]]:
    """The image blocks of ``messages[i]`` for ``i`` in ``indices``, as
    (message, block) positions, in the order the image limits remove them:
    turn by turn (a turn starts at an assistant message), the oldest first;
    within a turn by their place in their message counted from the first
    image, the last place first, the later message first on a tie."""
    turn_of: list[int] = []
    turn = -1
    for i, m in enumerate(messages):
        if m.get("role") == "assistant":
            turn = i
        turn_of.append(turn)
    keyed = []
    for i in indices:
        content = messages[i].get("content")
        if not isinstance(content, list):
            continue
        place = 0
        for j, item in enumerate(content):
            if _is_image_block(item):
                keyed.append(((turn_of[i], -place, -i), (i, j)))
                place += 1
    keyed.sort(key=lambda entry: entry[0])
    return [position for _, position in keyed]


def thinking_budget(model: str, reasoning_kwargs: dict[str, Any] | None) -> int:
    """Tokens a budget-based Claude model may spend thinking under these kwargs.

    LiteLLM maps ``reasoning_effort`` on pre-adaptive Claude to a fixed
    ``budget_tokens``, and the provider requires ``max_tokens`` above it. 0 for
    adaptive thinking, other providers, or no reasoning.
    """
    effort = (reasoning_kwargs or {}).get("reasoning_effort")
    if not effort:
        return 0
    try:
        with _quiet_litellm():
            provider = get_llm_provider(model)[1]
    except Exception:
        return 0  # a model litellm can't place has no budget it maps
    if provider != "anthropic" and not (
        provider in ("vertex_ai", "bedrock") and "claude" in model.lower()
    ):
        return 0
    try:
        mapped = AnthropicConfig._map_reasoning_effort(effort, model, provider)
    except Exception:
        # A litellm signature change once made this return 0 silently, which
        # under-sizes max_tokens for budget-based Claude; leave a trace, once
        # per model rather than on every threshold check.
        if model not in _budget_lookup_failures_logged:
            _budget_lookup_failures_logged.add(model)
            logger.warning(
                "thinking_budget_lookup_failed", extra={"model": model}, exc_info=True
            )
        return 0
    if mapped and mapped.get("type") == "enabled":
        return int(mapped["budget_tokens"])
    return 0


_budget_lookup_failures_logged: set[str] = set()


def _instruction_tokens() -> int:
    """Estimated size of the instruction a compaction call appends."""
    return estimate_token_count([{"role": "user", "content": COMPACTION_INSTRUCTION}])


def _model_output_ceiling(model: str) -> int | None:
    """The model's real output-token ceiling, or None when it isn't known.

    Backed by LiteLLM's model map. Any lookup failure (unmapped model) or a
    missing value means the caller applies no cap — this is a safety
    reduction, not a source of truth to fail loudly over. A retired model
    name gets its replacement's ceiling (``agentic.llm.retired_models``).
    """
    try:
        info = get_model_info(resolve_retired(model))
    except Exception:
        return None
    ceiling = info.get("max_output_tokens") or info.get("max_tokens")
    return int(ceiling) if ceiling else None


def _summary_max_tokens(
    model: str,
    request: list[dict[str, Any]],
    reasoning_kwargs: dict[str, Any] | None,
    context_model: str | None = None,
) -> int:
    """Output budget for the summary call.

    With reasoning on, thinking and the summary share ``max_tokens``, so the
    call asks for more — but only as much as fits under the safety margin the
    proactive threshold keeps (``_compact_buffer``). The estimate leaves out
    tool schemas and replayed reasoning, so that is a margin, not a guarantee
    against ``prompt_too_long``. Never less than the plain budget.

    A budget-based Claude model thinks within a fixed ``thinking_budget``
    that ``max_tokens`` must exceed, so that budget is added on top of the
    summary's share, which is sized on the room left after it.

    The window is resolved on ``context_model`` — the name the loop's
    threshold resolves — when given; the registry can answer differently for
    ``gpt-5`` and ``openai/gpt-5``. Otherwise on the unrouted name: the model
    registry knows ``openai/gpt-5.4``, not the ``openai/responses/gpt-5.4``
    route the call goes out under. The same resolved name is used to look up
    the model's output ceiling below.

    On a budget-based Claude model at high effort, ``thinking_budget`` plus
    the summary's own share can exceed the model's real output ceiling (e.g.
    16384 + 16000 = 32384 against a 32000 ceiling) — the provider rejects a
    ``max_tokens`` above its output limit, and the broad ``except`` around the
    call would swallow that as a silent no-op. When the ceiling is known, the
    result is capped at it (kept above ``budget`` so the call still asks for
    more than thinking alone needs).
    """
    if not reasoning_kwargs:
        return _SUMMARY_MAX_TOKENS
    budget = thinking_budget(model, reasoning_kwargs)
    resolved_model = context_model or model.replace("/responses/", "/", 1)
    window = resolve_context_window(resolved_model)
    room = window - _compact_buffer(window) - estimate_token_count(request)
    summary_part = max(
        _SUMMARY_MAX_TOKENS, min(_SUMMARY_WITH_REASONING_MAX_TOKENS, room - budget)
    )
    max_tokens = budget + summary_part
    ceiling = _model_output_ceiling(resolved_model)
    if ceiling is not None and max_tokens > ceiling:
        max_tokens = max(budget + 1, ceiling)
    return max_tokens


def compaction_output_reserve(
    max_output_tokens: int | None, reasoning: bool, thinking_budget: int = 0
) -> int | None:
    """The output budget ``get_context_threshold`` should reserve for a run.

    With reasoning on, a compaction's thinking and summary share up to
    ``_SUMMARY_WITH_REASONING_MAX_TOKENS``, plus a budget-based Claude
    model's ``thinking_budget``, and the call appends its instruction to the
    history; reserving all of it makes compaction fire while that room still
    exists. Without reasoning the caller's own ``max_tokens`` is reserved, as
    before.
    """
    if not reasoning:
        return max_output_tokens
    return max(
        max_output_tokens or 0,
        _SUMMARY_WITH_REASONING_MAX_TOKENS + thinking_budget + _instruction_tokens(),
    )


def compact_messages(
    messages: list[dict[str, Any]],
    model: str,
    api_key: str | None = None,
    tools: list[dict[str, Any]] | None = None,
    reasoning_kwargs: dict[str, Any] | None = None,
    context_model: str | None = None,
    task_message: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Summarize the conversation in-context on ``model`` and rebuild a short history.

    Appends a single summary instruction to the existing message prefix (so the
    cached history prefix is reused), extracts the ``<summary>`` block, and
    returns ``[system?, task?, {user: summary}, {user: CONTINUATION_NUDGE}]``.

    ``task_message`` is the user message that started the current run. A
    summary paraphrases it at best, and a model handed only the summary has
    answered "the question seems truncated" and gone on to something else, so
    it is carried over verbatim, right after the system message, like the
    system message itself. Without it the result is ``[system?, summary,
    nudge]`` as before.

    ``model`` must be the same model string the real agent call routes to (see
    ``Agent._compaction_model_for``), ``tools`` the same tool schemas it sends,
    and ``reasoning_kwargs`` the reasoning settings it sends (thinking and
    effort, or ``extra_body`` reasoning and ``include``; see
    ``Agent._compaction_reasoning_kwargs``). Providers key their prompt cache
    on all of it. The OpenAI-family, DeepSeek and OpenRouter endpoints cache an
    exact leading prefix automatically — tool definitions come first, so
    omitting or altering them makes this full-context call entirely
    cache-cold, defeating the reason we feed compaction the un-pruned history.
    Claude caches only up to explicit breakpoints and keys the prefix on
    thinking and effort too. On explicit-breakpoint routes this call therefore
    marks the leading system message and the last tool: the tools + system
    prefix the loop wrote at its system breakpoint. It never marks its own
    trailing instruction: its ``tool_choice`` differs from the loop's calls,
    which drops the provider's cached messages on any model, and the compacted
    history replaces this one, so a write there would never be read.
    ``tool_choice="none"`` keeps the model summarizing instead of trying to
    call a tool.

    With reasoning on, thinking and the summary share ``max_tokens``; see
    ``_summary_max_tokens``. ``context_model`` is the model name the loop's
    compaction threshold resolves its window on (``Agent._threshold_for``),
    so the output budget is sized against that same window.

    Messages are run through ``normalize_messages`` first: not every call site
    hands us already-normalized history, and non-standard bookkeeping keys
    (e.g. ``_injected``) or orphan ``tool`` messages make OpenAI-compatible
    endpoints reject the request with a 400 — which the broad ``except`` below
    would swallow, silently turning compaction into a no-op.

    On any failure the original ``messages`` list object is returned unchanged;
    callers detect "no progress" with an identity check (``result is messages``).
    """
    sanitized = normalize_messages(messages)

    if len(sanitized) <= 2:
        logger.warning(
            "Compaction skipped: too few messages to summarize "
            "(%d after normalization), keeping original messages",
            len(sanitized),
        )
        return messages

    if sanitized[-1].get("tool_calls"):
        logger.warning("Compaction skipped: last message has unanswered tool_calls")
        return messages

    system_msg = sanitized[0] if sanitized[0].get("role") == "system" else None
    summarize_request = sanitized + [
        {"role": "user", "content": COMPACTION_INSTRUCTION}
    ]
    # Breakpoints go on copies: `system_msg` above stays unmarked, so no
    # marker reaches the compacted history.
    request_messages, request_tools = add_cache_breakpoints(
        model, summarize_request, tools, mark_last_message=False
    )
    call_kwargs: dict[str, Any] = {
        "model": model,
        "messages": request_messages,
        "stream": False,
        "max_tokens": _summary_max_tokens(
            model, summarize_request, reasoning_kwargs, context_model
        ),
        "num_retries": _COMPACTION_NUM_RETRIES,
        "timeout": _COMPACTION_TIMEOUT_SECONDS,
    }
    if tools:
        call_kwargs["tools"] = request_tools
        call_kwargs["tool_choice"] = "none"
    if reasoning_kwargs:
        call_kwargs.update(reasoning_kwargs)

    try:
        response = litellm.completion(**call_kwargs, **api_key_kwargs(model, api_key))
        choice = response.choices[0]
        content = choice.message.content
        finish_reason = getattr(choice, "finish_reason", None)
    except Exception as e:  # best-effort; keep original on failure
        logger.warning("Compaction failed, keeping original messages: %s", e)
        return messages

    # Cut off before the summary ever opened: whatever came back is the
    # <analysis> scratchpad, not a summary. Installing it as the conversation
    # history would be worse than not compacting at all.
    if finish_reason in _TRUNCATED_FINISH_REASONS and not _summary_started(
        content or ""
    ):
        logger.warning(
            "Compaction output truncated (finish_reason=%s) before <summary> "
            "opened, keeping original messages",
            finish_reason,
        )
        return messages

    summary = _extract_summary(content)

    if not summary.strip():
        logger.warning(
            "Compaction produced an empty summary, keeping original messages"
        )
        return messages

    result: list[dict[str, Any]] = []
    if system_msg:
        result.append(system_msg)
    if task_message is not None:
        task_at = _task_index(sanitized, task_message)
        result.append(
            sanitized[task_at]
            if task_at is not None
            else {"role": "user", "content": task_message.get("content")}
        )
    result.append({"role": "user", "content": summary})
    result.append({"role": "user", "content": CONTINUATION_NUDGE})
    return result


_MAX_OUTPUT_TOKENS = 8000
_COMPACT_BUFFER = 13000
_COMPACT_BUFFER_FRACTION = 0.08
_COMPACT_BUFFER_MAX_FRACTION = 0.25
# Minimum share of the window kept available for input, as a fraction. The
# output reservation is capped so this much always survives: reserve plus
# buffer can exceed a small window outright (an 8k model against an 8k output
# reservation), and a non-positive threshold makes `token_estimate > threshold`
# unconditionally true — compaction then fires before the first request and
# replaces the user's question with a summary of nothing.
_MIN_INPUT_FRACTION = 0.25

_warned: set[str] = set()


def _warn_once(key: str, msg: str, *args: object) -> None:
    """Emit ``msg`` at WARNING the first time ``key`` is seen.

    ``get_context_threshold`` runs 2-3x per agent step, so an undeduped line
    here is log spam rather than a signal. Mirrors ``model_registry``'s dedupe.
    """
    if key in _warned:
        return
    _warned.add(key)
    logger.warning(msg, *args)


def _compact_buffer(window: int) -> int:
    """Safety margin below the window, proportional to it and bounded by it.

    ``estimate_token_count`` is a crude ``chars // 4`` heuristic that can
    undercount by several percent on non-English or dense technical text. A
    flat 13k buffer was a ~10% margin at 128k windows but only ~1.3% at 1M,
    so scale it with the window and keep 13k as the floor (which preserves
    the historical value for windows up to 162,500).

    The 13k floor is also capped at 25% of the window: on small models
    (gpt-4's 8192, gpt-3.5-turbo's 16385) a flat 13k buffer is most or all of
    the context. Large windows are unaffected — 8% is below 25% everywhere.
    """
    return min(
        max(_COMPACT_BUFFER, int(window * _COMPACT_BUFFER_FRACTION)),
        int(window * _COMPACT_BUFFER_MAX_FRACTION),
    )


def get_context_threshold(model: str, max_output_tokens: int | None = None) -> int:
    """Compaction threshold: the model's window minus room for output + a buffer.

    ``max_output_tokens`` is the agent's configured ``max_tokens`` — the value
    actually sent to the provider. Reserving a hardcoded ``_MAX_OUTPUT_TOKENS``
    while the caller asks for more output puts the threshold *above* the real
    input ceiling, so compaction never fires and the call 400s with the exact
    ``prompt_too_long`` this function exists to prevent. Reserve whichever is
    larger.

    The reservation is taken from ``effective_max_output_tokens``, which caps
    it to what the window can actually serve, so
    ``threshold + reserve + buffer <= window`` holds unconditionally and the
    threshold is always positive. There is deliberately no floor on the
    *result*: an unconditional floor fires whenever the computed threshold is
    merely small, and a large ``max_tokens`` makes it legitimately small. A 200k
    window reserving 128k of output computes a correct 56k threshold; flooring
    that to 100k shipped a threshold whose own output request overran the
    window by 28k. Since ``estimate_token_count`` is a ``chars // 4``
    undercount, a zero-or-negative margin means compaction declines to fire and
    the provider returns the ``prompt_too_long`` this function exists to
    prevent.
    """
    window = resolve_context_window(model)
    reserve = effective_max_output_tokens(model, max_output_tokens)
    return window - reserve - _compact_buffer(window)


def effective_max_output_tokens(
    model: str, max_output_tokens: int | None = None
) -> int:
    """The output reservation ``get_context_threshold`` subtracts from the window.

    Reserving more output than the window can give back leaves no room for
    input, so this caps the reservation to keep ``_MIN_INPUT_FRACTION`` of the
    window (plus the compaction buffer) available. Windows large enough to
    serve the request are untouched — a 200k window reserves a 128k request in
    full.

    This bounds only the *reservation*, i.e. the point at which compaction
    fires. It is deliberately **not** applied to the real call's ``max_tokens``:
    doing so would silently shorten the caller's requested output, and it is
    unsafe on input-only models (e.g. GPT-5, where ``resolve_context_window``
    returns the input ceiling and output is billed against a *separate* budget
    — capping output against the input window there would truncate legitimate
    output). Consequently, if a caller sets ``max_tokens`` above this ceiling,
    ``threshold + real_max_tokens`` can still exceed the window and the provider
    may reject; that residual is tied to the unresolved input-vs-total window
    question and is left for that decision rather than papered over here.
    """
    window = resolve_context_window(model)
    buffer = _compact_buffer(window)
    requested = max(max_output_tokens or 0, _MAX_OUTPUT_TOKENS)
    ceiling = window - buffer - int(window * _MIN_INPUT_FRACTION)
    if requested <= ceiling:
        return requested
    # Surfacing this here names the cause. Downstream it only shows up as a
    # truncated response or "postcondition violated", which name the symptom.
    _warn_once(
        f"output_capped:{model}:{window}:{requested}",
        "context_output_request_capped model=%s window=%d requested=%d "
        "buffer=%d; capping output request to %d to keep room for input",
        model,
        window,
        requested,
        buffer,
        ceiling,
    )
    return ceiling


_TRUNCATION_MARKER = "\n[... truncated ...]"


def _truncate_content(content: Any, max_chars: int) -> Any:
    """Shrink a message ``content`` field to at most ``max_chars`` characters.

    Mirrors ``_content_char_len``, so the result's measured length is really
    ``<= max_chars`` for both ``str`` and multimodal ``list[dict]`` content.
    """
    if max_chars <= 0:
        return ""
    if isinstance(content, str):
        if len(content) <= max_chars:
            return content
        if max_chars <= len(_TRUNCATION_MARKER):
            return content[:max_chars]
        return content[: max_chars - len(_TRUNCATION_MARKER)] + _TRUNCATION_MARKER
    if isinstance(content, list):
        out: list[Any] = []
        remaining = max_chars
        for item in content:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "text":
                text = item.get("text", "")
                if remaining <= 0:
                    continue
                kept_text = _truncate_content(text, remaining)
                remaining -= len(kept_text)
                out.append({**item, "text": kept_text})
            else:
                # Images and provider-specific blocks are opaque: they cannot
                # be clipped mid-payload, so they are kept whole or dropped.
                # The cost charged here is the one `_content_char_len` charges,
                # which is what keeps the postcondition enforceable.
                cost = _block_char_len(item)
                if cost > remaining:
                    continue
                remaining -= cost
                out.append(item)
        return out
    return _truncate_content(str(content) if content else "", max_chars)


def _fit_to_budget(
    messages: list[dict[str, Any]], target_tokens: int
) -> list[dict[str, Any]]:
    """Cap message contents so the whole list estimates at <= ``target_tokens``.

    Uses water-filling: find the largest per-message character cap under which
    the total fits, then truncate only the messages that exceed it. Dropping
    whole messages cannot help here — the caller has already retained the
    minimum viable tail, and a single oversized message (a giant tool result is
    the common case) must still be brought under target.

    Only ``content`` is truncated — ``tool_calls`` arguments are structured
    JSON that a provider parses, so clipping them mid-string would produce an
    invalid request. Their cost is instead subtracted from the budget up
    front, so the budget the water-filling works against is the room actually
    left for content. When tool-call payloads alone blow the budget the
    remainder goes non-positive, all content is dropped, and the caller's
    postcondition correctly reports that the target could not be met.
    """
    fixed_chars = sum(_tool_calls_char_len(m) for m in messages)
    char_budget = max(target_tokens, 0) * CHARS_PER_TOKEN - fixed_chars
    lengths = [_content_char_len(m.get("content", "") or "") for m in messages]
    if sum(lengths) <= char_budget:
        return messages

    lo, hi, cap = 0, max(lengths), 0
    while lo <= hi:
        mid = (lo + hi) // 2
        if sum(min(x, mid) for x in lengths) <= char_budget:
            cap = mid
            lo = mid + 1
        else:
            hi = mid - 1

    return [
        {**m, "content": _truncate_content(m.get("content"), cap)} if n > cap else m
        for m, n in zip(messages, lengths, strict=True)
    ]


def truncate_messages(
    messages: list[dict[str, Any]],
    target_tokens: int,
    task_message: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Drop oldest messages until the history fits under ``target_tokens``.

    Deterministic last-resort fallback for when ``compact_messages`` makes no
    progress: it performs no LLM call, so it cannot raise. Keeps the leading
    system message (if any) plus as many of the most recent messages as fit,
    then truncates the retained contents so the result really lands under
    ``target_tokens``.

    ``task_message`` is the user message that started the current run. It is
    the oldest message of the run, so a newest-first walk drops it first, and
    the model is left working without its question. When given and found it
    is pinned like the system message: kept whole and verbatim, placed right
    after the system message if the walk would have dropped it, and never
    clipped by the water-filling. If the system message and the request alone
    do not fit the target it competes like any other message, so the target is
    still met.

    Two postconditions are checked before returning, because the
    reactive-compaction call site persists this result as the conversation and
    cannot retry afterwards:

    1. The result never collapses to the system message alone when the input
       had real content. A retained tail that starts with a ``tool`` result
       would be discarded by ``normalize_messages`` as an orphan, so the
       boundary is walked back to include the originating assistant
       ``tool_calls`` message first.
    2. The result estimates at or under ``target_tokens``. Retaining one
       oversized message whole would leave the very next request over the
       provider's limit with no recovery left.

    These are explicit ``if`` checks rather than ``assert``s: ``python -O``
    strips assertions, which would silently reinstate the destroyed-conversation
    bug on a path that has no retry left. On a violation the failure is logged
    and the original ``messages`` list object is returned unchanged, matching
    ``compact_messages``' no-progress contract — callers detect it with an
    identity check (``result is messages``).
    """
    if not messages:
        return []

    try:
        return _truncate_messages_checked(messages, target_tokens, task_message)
    except Exception as e:
        # The docstring promises this cannot raise, and the reactive call site
        # relies on that — but it is not self-evidently true: normalize_messages
        # indexes `msg["role"]` unguarded, so a message without a role raises
        # KeyError. Fail closed to the no-progress contract.
        logger.warning(
            "truncate_messages failed unexpectedly (%s: %s); "
            "returning original messages unchanged",
            type(e).__name__,
            e,
        )
        return messages


def _truncate_messages_checked(
    messages: list[dict[str, Any]],
    target_tokens: int,
    task_message: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Body of ``truncate_messages``; see there for the contract."""
    system_msg = messages[0] if messages[0].get("role") == "system" else None
    rest = messages[1:] if system_msg else list(messages)
    pin_task = False

    if not rest:
        # System-only input. This still goes through the postconditions below
        # rather than returning early: a lone oversized system prompt is
        # exactly the case that used to slip out 500x over target, unfitted
        # and unwarned.
        result = normalize_messages(list(messages))
    else:
        budget = target_tokens - (
            estimate_token_count([system_msg]) if system_msg else 0
        )

        # The run's request is reserved whole up front, like the system
        # message, when it fits; the walk below then counts it as free.
        task_at = _task_index(rest, task_message)
        if task_at is not None:
            task_cost = estimate_token_count([rest[task_at]])
            if task_cost <= budget:
                pin_task = True
                budget -= task_cost
            else:
                task_at = None

        def cost_of(i: int) -> int:
            return 0 if i == task_at else estimate_token_count([rest[i]])

        # Newest-first walk; always retain at least the newest message.
        start = len(rest) - 1
        used = cost_of(start)
        for i in range(len(rest) - 2, -1, -1):
            cost = cost_of(i)
            if used + cost > budget:
                break
            start = i
            used += cost

        # Repair the boundary: a leading `tool` result is an orphan unless the
        # assistant message that issued its tool_call comes with it.
        #
        # Walk back onto that parent only while its *untruncatable* cost still
        # fits. `_fit_to_budget` shrinks `content` but never `tool_calls`
        # arguments (structured JSON a provider parses), so an oversized
        # `tool_calls` payload re-imported here can never be shed afterwards:
        # the result overshoots, the postcondition below fires, and the whole
        # truncation bails with no recovery left. Dropping the orphaned `tool`
        # result instead keeps the walk able to reach target. Content size is
        # deliberately not counted — it is always recoverable by truncation.
        fixed_used = sum(_tool_calls_char_len(m) for m in rest[start:])
        while start > 0 and rest[start].get("role") == "tool":
            parent_fixed = _tool_calls_char_len(rest[start - 1])
            if (fixed_used + parent_fixed) // CHARS_PER_TOKEN > budget:
                break
            start -= 1
            fixed_used += parent_fixed
        kept = rest[start:]
        while kept and kept[0].get("role") == "tool":
            kept = kept[1:]  # no affordable originating assistant — drop orphan
        if task_at is not None and task_at < start:
            kept = [rest[task_at], *kept]

        result = normalize_messages(([system_msg] if system_msg else []) + kept)

        if not [m for m in result if m.get("role") != "system"]:
            # Everything was dropped as unpairable. Preserve the newest content
            # as a plain user message rather than a bare system prompt.
            newest = rest[-1]
            result = ([system_msg] if system_msg else []) + [
                {"role": "user", "content": newest.get("content") or ""}
            ]

    # Fit only the unpinned messages. The system message is reserved whole in
    # the budget walk above, and it carries the agent's operating and safety
    # rules; water-filling caps uniformly, so including it here truncated a
    # long system prompt mid-sentence and the reactive path then persisted
    # that as the conversation's rules. The run's request is reserved the same
    # way when it was pinned.
    pinned = set()
    if result and result[0].get("role") == "system":
        pinned.add(0)
    if pin_task:
        task_in_result = _task_index(result, task_message)
        if task_in_result is not None:
            pinned.add(task_in_result)
    pinned_tokens = estimate_token_count([result[i] for i in sorted(pinned)])
    if pinned == set(range(len(pinned))):
        # The pinned messages lead the list: fit the tail after them.
        head, tail = result[: len(pinned)], result[len(pinned) :]
        result = head + _fit_to_budget(tail, target_tokens - pinned_tokens)
    else:
        # The request sits inside the retained tail: fit around it in place.
        others = [m for i, m in enumerate(result) if i not in pinned]
        fitted = iter(_fit_to_budget(others, target_tokens - pinned_tokens))
        result = [m if i in pinned else next(fitted) for i, m in enumerate(result)]

    input_has_content = any(m.get("role") != "system" for m in messages)
    if input_has_content and not [m for m in result if m.get("role") != "system"]:
        logger.warning(
            "truncate_messages postcondition violated (system-only result): "
            "input_messages=%d result_messages=%d target_tokens=%d; "
            "returning original messages unchanged",
            len(messages),
            len(result),
            target_tokens,
        )
        return messages

    result_tokens = estimate_token_count(result)
    if result_tokens > target_tokens:
        logger.warning(
            "truncate_messages postcondition violated (overshot target): "
            "input_messages=%d input_tokens=%d result_messages=%d "
            "result_tokens=%d target_tokens=%d; returning original messages "
            "unchanged",
            len(messages),
            estimate_token_count(messages),
            len(result),
            result_tokens,
            target_tokens,
        )
        return messages

    return result


def prune_messages(
    messages: list[dict[str, Any]], keep_last_n_turns: int = 3
) -> list[dict[str, Any]]:
    if not messages:
        return messages
    user_indices = [i for i, m in enumerate(messages) if m["role"] == "user"]
    if keep_last_n_turns > 0 and len(user_indices) > keep_last_n_turns:
        protect_from = user_indices[-keep_last_n_turns]
    else:
        protect_from = len(messages)
    result = []
    for i, msg in enumerate(messages):
        if msg["role"] == "tool" and i < protect_from:
            result.append(
                {
                    "role": "tool",
                    "tool_call_id": msg.get("tool_call_id", ""),
                    "content": "[Previous tool result removed to save context]",
                }
            )
        else:
            result.append(msg)
    return result
