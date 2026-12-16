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
from collections.abc import Callable, Mapping
from pathlib import Path
from types import MappingProxyType

import litellm

logger = logging.getLogger(__name__)

litellm.modify_params = True

# Names of models a provider has shut down run as their replacement.
from agentic.llm.retired_models import install_aliases  # noqa: E402

install_aliases()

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

# Lyceum (https://lyceum.technology): registered the same way, see below.
LYCEUM_PROVIDER = "lyceum"
LYCEUM_API_BASE_DEFAULT = "https://api.lyceum.technology/openai/v1"

# The providers this module adds to litellm's openai_like registry, each with
# the env var that holds its API key. litellm sends an openai_like provider's
# request with OPENAI_API_KEY (or litellm.api_key / litellm.openai_key) when
# the provider's own key is missing, so agentic never lets litellm resolve
# the key for these: agentic.llm.routing.api_key_kwargs passes it explicitly,
# or raises MissingProviderKeyError before anything is sent.
OPENAI_LIKE_PROVIDER_KEY_ENVS: Mapping[str, str] = MappingProxyType(
    {
        BERGET_PROVIDER: "BERGET_API_KEY",
        LYCEUM_PROVIDER: "LYCEUM_API_KEY",
    }
)
OPENAI_LIKE_PROVIDERS: frozenset[str] = frozenset(OPENAI_LIKE_PROVIDER_KEY_ENVS)

# The most bytes one request body may have, for a provider that refuses a
# larger request (HTTP 413) well below the size the inline image guard allows
# by default (agentic.agent.compaction.DEFAULT_MAX_INLINE_IMAGE_BYTES). The
# guard then keeps the request's images within what is left of this limit
# after the rest of the request. A provider not listed keeps the default.
# ``AGENT_PROVIDER_MAX_REQUEST_BYTES`` adds or changes limits per process
# (agentic.agent.compaction.provider_max_request_bytes).
#
# Lyceum: the limit is 16 MiB of request body. A body of 16,777,216 bytes
# passed and one of 16,777,217 got HTTP 413 (measured 2026-12-08); an
# over-limit body is sometimes refused by a reset connection instead, which
# litellm reports as "Connection error.". 15 MB leaves a margin of about
# 1.7 MB.
PROVIDER_MAX_REQUEST_BYTES: Mapping[str, int] = MappingProxyType(
    {
        LYCEUM_PROVIDER: 15_000_000,
    }
)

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


def _register_openai_like_provider(
    provider: str, base_url: str, api_key_env: str, api_base_env: str
) -> bool:
    """Add ``provider`` to litellm's openai_like provider registry unless it's
    already there. False (with a warning) when this litellm has no registry
    in the expected place."""
    try:
        from litellm.llms.openai_like.json_loader import (
            JSONProviderRegistry,
            SimpleProviderConfig,
        )

        JSONProviderRegistry.load()  # no-op once litellm has loaded it
        providers = JSONProviderRegistry._providers
        if provider not in providers:
            providers[provider] = _ADDED_PROVIDER_CONFIGS[provider] = (
                SimpleProviderConfig(
                    provider,
                    {
                        "base_url": base_url,
                        "api_key_env": api_key_env,
                        "api_base_env": api_base_env,
                    },
                )
            )
    except Exception:
        logger.warning(
            "%s_provider_not_registered: litellm's openai_like provider "
            "registry is not where this version of agentic expects it; "
            "%s/ models will not resolve",
            provider,
            provider,
            exc_info=True,
        )
        return False
    return True


def _register_models(models: dict[str, dict]) -> None:
    """Register the entries litellm's model map doesn't have yet. Deep-copied
    so the map never shares an object with ``models`` or with another
    entry."""
    missing = {
        model: copy.deepcopy(entry)
        for model, entry in models.items()
        if model not in litellm.model_cost
    }
    if missing:
        litellm.register_model(missing)


# The SimpleProviderConfig this module put into litellm's registry, by
# provider; a provider litellm already had is not in it.
_ADDED_PROVIDER_CONFIGS: dict[str, object] = {}


def _litellm_replay_table() -> dict | None:
    """litellm's table of register_model payloads, replayed after a cost-map
    refresh (a private attribute; None if this litellm has none)."""
    table = getattr(litellm.utils, "_runtime_registered_model_cost", None)
    return table if isinstance(table, dict) else None


def _register_provider_models(
    provider: str, model_ids: tuple[str, ...], register: Callable[[], None]
) -> bool:
    """Run ``register`` (the provider's register_model calls). Should litellm
    refuse, log a warning instead of breaking ``import agentic``, and take the
    provider back out: its ids would otherwise be callable with no entry in
    the model map (no price, no capabilities). False in that case."""
    absent = [model for model in model_ids if model not in litellm.model_cost]
    replay = _litellm_replay_table()
    replayed = {
        model: replay[model]
        for model in model_ids
        if replay is not None and model in replay
    }
    try:
        register()
    except Exception:
        logger.warning(
            "%s_models_not_registered: litellm.register_model refused the %s "
            "models; %s/ models will not resolve",
            provider,
            provider,
            provider,
            exc_info=True,
        )
        for model in absent:
            litellm.model_cost.pop(model, None)
        # register_model records every payload for replay before it applies
        # any, so a call that failed partway would bring the models back at
        # the next cost-map refresh, with the provider gone.
        if replay is not None:
            for model in model_ids:
                if model in replayed:
                    replay[model] = replayed[model]
                else:
                    replay.pop(model, None)
        added = _ADDED_PROVIDER_CONFIGS.pop(provider, None)
        try:
            from litellm.llms.openai_like.json_loader import JSONProviderRegistry

            if (
                added is not None
                and JSONProviderRegistry._providers.get(provider) is added
            ):
                del JSONProviderRegistry._providers[provider]
        except Exception:
            logger.debug("%s_provider_not_removed", provider, exc_info=True)
        return False
    return True


def _register_berget_provider() -> bool:
    return _register_openai_like_provider(
        BERGET_PROVIDER,
        BERGET_API_BASE_DEFAULT,
        OPENAI_LIKE_PROVIDER_KEY_ENVS[BERGET_PROVIDER],
        "BERGET_API_BASE",
    )


# False when litellm's openai_like registry could not take the provider, or
# litellm refused its models; berget/ ids are then neither callable nor
# described in litellm's model map.
BERGET_PROVIDER_REGISTERED: bool = _register_berget_provider() and (
    _register_provider_models(
        BERGET_PROVIDER, BERGET_MODEL_IDS, lambda: _register_models(BERGET_MODELS)
    )
)


# ===== Lyceum: a second OpenAI-compatible provider litellm doesn't know =====
#
# Lyceum (https://lyceum.technology) serves open-weight models behind an
# OpenAI-compatible API. Registered like Berget above, with the same guards:
# `lyceum/<model>` ids call LYCEUM_API_BASE_DEFAULT with
#   LYCEUM_API_KEY   (required to call; an explicit api_key= wins)
#   LYCEUM_API_BASE  (optional; defaults to LYCEUM_API_BASE_DEFAULT)
# tests/llm/test_lyceum.py pins the behaviour.
#
# Two things differ from Berget:
#
# - The models differ from each other in what they take: GLM-5.3 is text only
#   (an image part is rejected with HTTP 400), and Kimi K3.1 Pro rejects two
#   of the seven reasoning_effort values.
# - litellm's main branch already has the provider and, in its live cost map,
#   entries for these models; the pinned litellm (1.103.2) has neither. A
#   process whose import-time download of the live map succeeds therefore
#   starts with litellm's entries, which the guard leaves in place. They are
#   copied from Lyceum's model list, not measured: they have no
#   reasoning_effort levels and state a larger context window than the API
#   enforces. So the keys measured against the API here (_LYCEUM_MEASURED_KEYS:
#   the context window, the reasoning_effort levels and image input) are
#   written over whichever entry is in the map. Once the pinned litellm ships
#   the provider and its entries carry these values, this section can be
#   deleted.

# The reasoning_effort values Lyceum accepts (verified live 2026-12-06). Both
# GLM models take all seven.
LYCEUM_REASONING_EFFORT_LEVELS: tuple[str, ...] = (
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
)

# Kimi K3.1 Pro on Lyceum answers `minimal` and `xhigh` with HTTP 400.
# Declaring only the levels it takes makes routing.normalize_reasoning_effort
# send the nearest one instead: minimal -> low, xhigh -> max.
LYCEUM_KIMI_REASONING_EFFORT_LEVELS: tuple[str, ...] = (
    # `none` is accepted although the 400 for `minimal` or `xhigh` says the
    # supported values are `low`, `medium`, `high` and `max`: Kimi K3.1 Pro
    # with reasoning_effort "none" returned HTTP 200 with 0 reasoning tokens
    # (measured 2026-12-06, as a raw request and through agentic).
    "none",
    "low",
    "medium",
    "high",
    "max",
)

# Lyceum's model list gives a context length of 1048576 for every model, but
# the API refuses a prompt over 1000000 tokens: a 1056001-token prompt to
# GLM-5.3 Flash got HTTP 400 "This conversation (1,056,001 tokens) exceeds
# the model's context window (1,000,000 tokens)" (measured 2026-12-06). Only
# GLM-5.3 Flash was measured; the other two are registered at the same
# 1000000 rather than at the larger listed value.
_LYCEUM_CONTEXT_WINDOW = 1_000_000

_LYCEUM_CHAT_MODEL = {
    "litellm_provider": LYCEUM_PROVIDER,
    "mode": "chat",
    "max_input_tokens": _LYCEUM_CONTEXT_WINDOW,
    # The API accepts a larger max_tokens; 65536 is what the model list states.
    "max_output_tokens": 65_536,
    "max_tokens": 65_536,
    "supports_function_calling": True,
    "supports_tool_choice": True,
    "supports_vision": True,
    "supports_reasoning": True,
    "reasoning_effort_levels": LYCEUM_REASONING_EFFORT_LEVELS,
}

# Lyceum's model ids keep Lyceum's own (lowercase) form. Prices are Lyceum's
# list prices, which are in USD per 1M tokens (input / cached input / output).
LYCEUM_MODELS: dict[str, dict] = {
    # Kimi K3.1 Pro: USD 2.00 in / 0.20 cached in / 10.00 out.
    "lyceum/moonshotai/kimi-k3.1-pro": {
        **_LYCEUM_CHAT_MODEL,
        "reasoning_effort_levels": LYCEUM_KIMI_REASONING_EFFORT_LEVELS,
        "input_cost_per_token": 2.00e-6,
        "cache_read_input_token_cost": 0.20e-6,
        "output_cost_per_token": 10.00e-6,
    },
    # GLM-5.3: USD 1.40 in / 0.26 cached in / 4.40 out. Text only.
    "lyceum/z-ai/glm-5.3": {
        **_LYCEUM_CHAT_MODEL,
        "supports_vision": False,
        "input_cost_per_token": 1.40e-6,
        "cache_read_input_token_cost": 0.26e-6,
        "output_cost_per_token": 4.40e-6,
    },
    # GLM-5.3 Flash: USD 0.20 in / 0.05 cached in / 0.50 out.
    "lyceum/z-ai/glm-5.3-flash": {
        **_LYCEUM_CHAT_MODEL,
        "input_cost_per_token": 0.20e-6,
        "cache_read_input_token_cost": 0.05e-6,
        "output_cost_per_token": 0.50e-6,
    },
}

LYCEUM_MODEL_IDS: tuple[str, ...] = tuple(LYCEUM_MODELS)


def _register_lyceum_provider() -> bool:
    return _register_openai_like_provider(
        LYCEUM_PROVIDER,
        LYCEUM_API_BASE_DEFAULT,
        OPENAI_LIKE_PROVIDER_KEY_ENVS[LYCEUM_PROVIDER],
        "LYCEUM_API_BASE",
    )


# The keys of a LYCEUM_MODELS entry that were measured against the API. They
# hold whichever entry is in litellm's model map. supports_vision is among
# them so that GLM-5.3, which answers an image part with HTTP 400, is never
# reported as taking images, whatever an entry of litellm's says; Kimi K3.1
# Pro and GLM-5.3 Flash take them (all three measured 2026-12-06).
_LYCEUM_MEASURED_KEYS = (
    "max_input_tokens",
    "reasoning_effort_levels",
    "supports_vision",
)


def _register_lyceum_models() -> None:
    """One register_model call with a complete entry per model: LYCEUM_MODELS'
    entry, overlaid with the values of litellm's entry where its map has one
    (prices, other capabilities), overlaid with the measured keys.

    Complete, because litellm keeps each model's latest payload and replays
    it after a cost-map refresh. A refresh can adopt a map without these ids
    (litellm's bundled map, after an import that saw the live one); a payload
    of the measured keys alone would then leave a three-key stub, with no
    prices (calls costed at 0) and no reasoning. One call, because a second
    call would replace the first payload in that replay table."""
    payloads = {}
    for model, entry in LYCEUM_MODELS.items():
        litellm_entry = litellm.model_cost.get(model) or {}
        payloads[model] = copy.deepcopy(
            {
                **entry,
                **{k: v for k, v in litellm_entry.items() if v is not None},
                **{key: entry[key] for key in _LYCEUM_MEASURED_KEYS},
            }
        )
    litellm.register_model(payloads)


# False when litellm's openai_like registry could not take the provider, or
# litellm refused its models; lyceum/ ids are then not callable and agentic
# adds nothing to litellm's model map for them.
LYCEUM_PROVIDER_REGISTERED: bool = _register_lyceum_provider() and (
    _register_provider_models(
        LYCEUM_PROVIDER, LYCEUM_MODEL_IDS, _register_lyceum_models
    )
)
