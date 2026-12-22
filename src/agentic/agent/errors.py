"""Error classification for recovery routing in the ReAct loop."""

from __future__ import annotations

# A request refused for its size in bytes, not in tokens. The Claude API
# documents the 413 error type ``request_too_large`` ("Request exceeds the
# maximum allowed number of bytes", https://platform.claude.com/docs/en/api/errors);
# the others are the HTTP reason phrases for status 413. LiteLLM maps this
# provider's 413 to a BadRequestError, so the status code itself is usually
# gone and only the text is left. Lyceum answers a body over its limit with
# 413 and {"error": {"message": "request body too large", "type":
# "request_entity_too_large_error"}} (measured 2026-12-08); litellm keeps the
# 413 as ``status_code`` only when it built the error from the response, and
# writes the status into the text of an OpenAI-compatible provider's error
# as "Error code: 413".
_REQUEST_TOO_LARGE_PATTERNS = [
    "request_too_large",
    "request too large",
    "request entity too large",
    "payload too large",
    "content too large",
    "request body too large",
    "request_entity_too_large",
    "error code: 413",
]

# A request refused because of how many images it carries. One pattern only,
# the one that provider documentation states: on the Claude API a request with
# more than 20 images gets a lower per-image dimension limit, and an image
# over it is "rejected with an invalid_request_error whose message references
# 'many-image requests'"; keeping the request to 20 images or fewer is the
# documented way out
# (https://platform.claude.com/docs/en/build-with-claude/vision). The
# documentation checked (Claude API, OpenAI) does not give the text of the
# error for exceeding the per-request image count itself, so none is matched
# here; ``AGENT_MAX_IMAGES_PER_REQUEST`` is the way to stay under such a limit.
_TOO_MANY_IMAGES_PATTERNS = ["many-image requests"]

# Both kinds above are listed here too: the loop first answers them by sending
# fewer images (``is_request_too_large``, ``is_too_many_images``) and, if the
# provider still refuses, falls through to the recovery for a prompt that is
# too long.
_PROMPT_TOO_LONG_PATTERNS = [
    "prompt is too long",
    "context_length_exceeded",
    "maximum context length",
    "413",
    "too many tokens",
    *_REQUEST_TOO_LARGE_PATTERNS,
    *_TOO_MANY_IMAGES_PATTERNS,
]
# Lyceum's refusal of a prompt over the window: HTTP 400, error type
# ``bad_request_error`` (the type of every bad parameter there), no
# ``error.code``, so only the message tells it apart: "This conversation
# (1,056,001 tokens) exceeds the model's context window (1,000,000 tokens).
# ..." (measured 2026-12-06). Matched as two parts without the apostrophe:
# the text reaches classify_error as the repr of the response body, which
# writes it ``model\'s`` once the message also holds a double quote, and a
# typographic apostrophe would miss as well.
_CONTEXT_WINDOW_OVERFLOW_PARTS = ("exceeds the model", "context window")

_MAX_OUTPUT_PATTERNS = ["max_tokens", "maximum output", "output token limit"]
_AUTH_PATTERNS = [
    "invalid api key",
    "authentication",
    "unauthorized",
    "permission denied",
]


def classify_error(error: Exception | None) -> str | None:
    if error is None:
        return None
    error_type = type(error).__name__
    if error_type == "RateLimitError":
        return "rate_limit"
    # MissingProviderKeyError: no key for a Berget / Lyceum model, nothing was
    # sent (agentic.llm.routing.api_key_kwargs).
    if error_type in (
        "AuthenticationError",
        "PermissionDeniedError",
        "MissingProviderKeyError",
        "ProviderKeyScopeError",
    ):
        return "unrecoverable"
    # By type, before the text patterns below: litellm appends "time taken=<s>
    # seconds" to a timeout's message, whose digits read as a 413/5xx status.
    # litellm has already retried the call, so the run fails rather than
    # compacting or falling back.
    if error_type in ("Timeout", "APITimeoutError"):
        return "unrecoverable"
    msg = str(error).lower()
    if getattr(error, "status_code", None) == 413:
        return "prompt_too_long"
    for p in _PROMPT_TOO_LONG_PATTERNS:
        if p in msg:
            return "prompt_too_long"
    if all(part in msg for part in _CONTEXT_WINDOW_OVERFLOW_PARTS):
        return "prompt_too_long"
    for p in _MAX_OUTPUT_PATTERNS:
        if p in msg:
            return "max_output_tokens"
    for p in _AUTH_PATTERNS:
        if p in msg:
            return "unrecoverable"
    if "server error" in msg or "500" in msg or "502" in msg or "503" in msg:
        return "model_error"
    return "unrecoverable"


def is_key_rejection(error: Exception | None) -> bool:
    """Whether ``error`` says the call's key cannot be used: the provider
    refused it (401 / 403), or there was no usable key and nothing was sent
    (``MissingProviderKeyError``, ``ProviderKeyScopeError``)."""
    if error is None:
        return False
    if type(error).__name__ in (
        "AuthenticationError",
        "PermissionDeniedError",
        "MissingProviderKeyError",
        "ProviderKeyScopeError",
    ):
        return True
    return getattr(error, "status_code", None) in (401, 403)


def is_request_too_large(error: Exception | None) -> bool:
    """Whether the provider refused the request for its size in bytes.

    Such a request is not helped by compaction's token arithmetic: inline
    images are what makes a request large in bytes and they are cheap in
    tokens. The loop sends fewer of them instead.
    """
    if error is None:
        return False
    if getattr(error, "status_code", None) == 413:
        return True
    msg = str(error).lower()
    return any(p in msg for p in _REQUEST_TOO_LARGE_PATTERNS)


def is_too_many_images(error: Exception | None) -> bool:
    """Whether the provider refused the request because of the number of
    images in it (see ``_TOO_MANY_IMAGES_PATTERNS`` for what is matched)."""
    if error is None:
        return False
    msg = str(error).lower()
    return any(p in msg for p in _TOO_MANY_IMAGES_PATTERNS)


def classify_finish_reason(finish_reason: str | None) -> str | None:
    if finish_reason in ("length", "max_tokens"):
        return "max_output_tokens"
    return None
