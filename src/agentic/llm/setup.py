"""Global LiteLLM configuration. Imported once at package load.

modify_params=True makes LiteLLM auto-drop unsupported params on retry. The
specific case it covers: when an OpenAI-compatible client sends `thinking={...}`
to Anthropic on a tool-result turn but the prior assistant message is missing
`thinking_blocks`, LiteLLM drops the `thinking` param instead of returning 400.

Two flags from the v2.0 spec (route_all_chat_openai_to_responses,
reasoning_auto_summary) DO NOT EXIST as globals in litellm 1.80.0 (and
were not load-bearing in 1.83.14 either — the per-call responses/ model
prefix is the verified mechanism). Per-call routing via the responses/ model
prefix and extra_body is used instead — see agentic/llm/routing.py (Task 4).
"""

import copy
import json
import logging
from pathlib import Path

import litellm

logger = logging.getLogger(__name__)

litellm.modify_params = True

# Models released after the cost map bundled with the pinned litellm
# (1.103.2) was cut: claude-opus-5-5, claude-sonnet-5-5, gpt-6-luna,
# gpt-6-sol and gpt-6.1-sol. litellm only picks up a brand-new model when its own runtime
# download of the live cost map succeeds, so whether the entry exists is a
# function of network conditions at import time, not of the litellm version
# pinned. Without an entry:
#   - a bare OpenAI id (gpt-6-luna) resolves to no provider at all, so the
#     call fails before it is sent;
#   - litellm.supports_reasoning() is False, so agentic drops the requested
#     reasoning effort and the model silently runs at its provider default;
#   - max_tokens falls back to litellm's generic default of 4096, which on
#     always-on-thinking Claude includes the thinking, so replies truncate;
#   - Claude 5.5 is missing supports_sampling_params=False, so litellm
#     forwards temperature to a model that rejects it with HTTP 400 instead
#     of dropping it;
#   - cost reporting returns 0.
#
# model_cost_additions.json holds litellm's own entries for these models,
# copied verbatim from the cost map on litellm's main branch (commit
# aa601ce4, 2026-10-01) -- capability flags (supports_adaptive_thinking,
# thinking_always_on, supports_sampling_params, the *_reasoning_effort
# flags) as well as prices, so the request shapes and cost figures match
# what the next litellm release will produce.
#
# Each entry is guarded so it never overrides one litellm already has,
# whether that's a future litellm release that ships the model itself or a
# successful runtime download of the live map in this process. Once the
# pinned litellm's bundled map has a model, its entry here is dead weight
# and can be deleted.
_ADDITIONS_PATH = Path(__file__).with_name("model_cost_additions.json")
_ADDITIONS: dict[str, dict] = json.loads(_ADDITIONS_PATH.read_text())

REGISTERED_MODEL_IDS: tuple[str, ...] = tuple(sorted(_ADDITIONS))

_missing = {
    model: entry
    for model, entry in _ADDITIONS.items()
    if model not in litellm.model_cost
}
if _missing:
    # register_model resolves each entry's provider and prints litellm's
    # "Provider List" banner to stdout for the bare OpenAI ids it doesn't
    # know yet -- the very ids being registered.
    _previous_suppress = litellm.suppress_debug_info
    litellm.suppress_debug_info = True
    try:
        litellm.register_model(_missing)
    finally:
        litellm.suppress_debug_info = _previous_suppress


# ===== Berget AI: an OpenAI-compatible provider litellm doesn't know =====
#
# Berget AI (https://berget.ai) serves open-weight models from EU data centres
# behind an OpenAI-compatible API (/chat/completions with streaming, tools,
# image input and `reasoning_content` in replies). litellm has no `berget`
# provider, but its JSON "openai_like" provider registry -- the table behind
# the providers it ships in providers.json -- is consulted by
# get_llm_provider for every `prefix/model` id. Adding one entry to it here,
# at import time, makes `berget/<model>` work for every litellm call in the
# process: completion, acompletion, streaming, tools, completion_cost,
# supports_reasoning, get_model_info. Credentials and endpoint come from
#   BERGET_API_KEY   (required to call; an explicit api_key= wins)
#   BERGET_API_BASE  (optional; defaults to BERGET_API_BASE_DEFAULT)
#
# The registry's provider table is a private class attribute
# (JSONProviderRegistry._providers), so the registration is guarded: an
# existing `berget` entry (a litellm release that ships the provider itself)
# is never replaced, and a litellm that moved or renamed the registry logs a
# warning instead of breaking `import agentic`. In that case the Berget model
# entries are not registered either, so get_model_info and capability checks
# don't advertise ids that cannot be called, and BERGET_PROVIDER_REGISTERED is
# False for callers that want to gate on it. tests/llm/test_berget.py pins the
# behaviour, so a litellm upgrade that breaks it fails CI rather than
# production.
#
# A JSON provider has no entry in litellm's LlmProviders enum, so litellm
# checks its request params against the generic OpenAI list, which lacks
# reasoning_effort, and silently drops it. agentic.llm.routing therefore
# allow-lists reasoning_effort for reasoning models of the providers in
# OPENAI_LIKE_PROVIDERS.
BERGET_PROVIDER = "berget"
BERGET_API_BASE_DEFAULT = "https://api.berget.ai/v1"

# Providers this module adds to litellm's openai_like registry.
OPENAI_LIKE_PROVIDERS: frozenset[str] = frozenset({BERGET_PROVIDER})

# Berget bills in EUR per 1M tokens; Powabase accounts in USD. Converted at a
# fixed 1 EUR = 1.17 USD (December 2026); update with the prices.
_EUR_TO_USD = 1.17


def _usd_per_token(eur_per_million_tokens: float) -> float:
    return round(eur_per_million_tokens * _EUR_TO_USD / 1_000_000, 15)


# The reasoning_effort values Berget accepts on both models (verified live
# 2026-12-04): any other value is rejected with HTTP 400. Declared in full so
# routing sends every level as requested instead of rounding medium, xhigh or
# max onto a narrower ladder. A tuple, so no caller can mutate the levels
# litellm reads.
BERGET_REASONING_EFFORT_LEVELS: tuple[str, ...] = (
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
)

_BERGET_CHAT_MODEL = {
    "litellm_provider": BERGET_PROVIDER,
    "mode": "chat",
    "max_output_tokens": 64_000,
    "max_tokens": 64_000,
    "supports_function_calling": True,
    "supports_tool_choice": True,
    "supports_vision": True,
    "supports_reasoning": True,
    "reasoning_effort_levels": BERGET_REASONING_EFFORT_LEVELS,
}

# Berget's model ids keep Berget's own casing. Prices: Berget's list prices in
# EUR per 1M tokens (input / cached input / output), converted above. A model
# without a cached-input price bills cached tokens at the full input rate.
# Context windows are the ones Berget's context_length_exceeded error states:
# 1048576 for GLM-5.3 Flash (a 583k-token prompt succeeded), 327680 for Kimi
# K3.1 Pro, registered as 320000 for a margin. Max output is not published;
# 64000 is the conservative value.
BERGET_MODELS: dict[str, dict] = {
    # GLM-5.3 Flash: fast tier. EUR 0.25 in / 0.50 out.
    "berget/zai-org/GLM-5.3-Flash": {
        **_BERGET_CHAT_MODEL,
        "max_input_tokens": 1_048_576,
        "input_cost_per_token": _usd_per_token(0.25),
        "cache_read_input_token_cost": _usd_per_token(0.25),
        "output_cost_per_token": _usd_per_token(0.50),
    },
    # Kimi K3.1 Pro: flagship tier. EUR 3.00 in / 0.90 cached in / 10.00 out.
    "berget/moonshotai/Kimi-K3.1-Pro": {
        **_BERGET_CHAT_MODEL,
        "max_input_tokens": 320_000,
        "input_cost_per_token": _usd_per_token(3.00),
        "cache_read_input_token_cost": _usd_per_token(0.90),
        "output_cost_per_token": _usd_per_token(10.00),
    },
}

BERGET_MODEL_IDS: tuple[str, ...] = tuple(BERGET_MODELS)


def _register_berget_provider() -> bool:
    """Add `berget` to litellm's openai_like provider registry unless it's
    already there. False (with a warning) when this litellm has no registry
    in the expected place."""
    try:
        from litellm.llms.openai_like.json_loader import (
            JSONProviderRegistry,
            SimpleProviderConfig,
        )

        JSONProviderRegistry.load()  # no-op once litellm has loaded it
        providers = JSONProviderRegistry._providers
        if BERGET_PROVIDER not in providers:
            providers[BERGET_PROVIDER] = SimpleProviderConfig(
                BERGET_PROVIDER,
                {
                    "base_url": BERGET_API_BASE_DEFAULT,
                    "api_key_env": "BERGET_API_KEY",
                    "api_base_env": "BERGET_API_BASE",
                },
            )
    except Exception:
        logger.warning(
            "berget_provider_not_registered: litellm's openai_like provider "
            "registry is not where this version of agentic expects it; "
            "berget/ models will not resolve",
            exc_info=True,
        )
        return False
    return True


# False when litellm's openai_like registry could not take the provider;
# berget/ ids are then neither callable nor described in litellm's model map.
BERGET_PROVIDER_REGISTERED: bool = _register_berget_provider()

if BERGET_PROVIDER_REGISTERED:
    # Deep-copied so litellm's model map never shares an object with
    # BERGET_MODELS or with another entry.
    _missing_berget = {
        model: copy.deepcopy(entry)
        for model, entry in BERGET_MODELS.items()
        if model not in litellm.model_cost
    }
    if _missing_berget:
        litellm.register_model(_missing_berget)
