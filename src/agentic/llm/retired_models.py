"""Models a provider has shut down, and the model each one now runs as.

A call naming a shut-down model fails at the provider (OpenAI answers 404).
Agents, knowledge-base configs and stored settings keep the name they were
saved with, so the name is mapped instead, in two places:

- ``resolve`` gives the name agentic's routing (``agentic.llm.routing``)
  looks a model up under, so the reasoning efforts, the default effort and
  the temperature rule of the replacement apply, not those of the retired
  model. A retired name is never asked about directly.
- ``install_aliases`` adds each entry to litellm's ``model_alias_map``, which
  rewrites the name on the wire. ``litellm.completion``, ``acompletion`` and
  the Router consult the map before they resolve a provider;
  ``litellm.responses()`` / ``aresponses()`` and ``embedding()`` do not, so a
  direct call to those still sends the retired name. The map is installed
  when ``agentic`` is imported (``agentic.llm.setup``) and so also covers the
  host's own ``completion`` calls. Because the alias runs before provider
  resolution, a bare retired name is rewritten even when a call passes
  ``custom_llm_provider="azure"``.

A call naming a retired model is priced as the replacement: litellm prices a
call from the model it sent.

Which replacement
    OpenAI shut down gpt-5, gpt-5-mini, gpt-5-nano, gpt-5-pro, o3 and o3-pro
    on 2026-12-11, and o1, o1-pro, o3-mini, o4-mini, gpt-4.1-nano and the
    last GPT-4 and GPT-3.5 chat models on 2026-10-23 (some of their snapshots
    went earlier in 2026). Each runs the gpt-5.4 model
    of its tier: flagship and o-series reasoning models and GPT-4 run gpt-5.4,
    pro models gpt-5.4-pro, small reasoning models and GPT-3.5 gpt-5.4-mini,
    nano models gpt-5.4-nano. Dated snapshots follow their model.

    OpenAI's own successors (gpt-6.2-sol, gpt-6.1-terra, gpt-6-luna and the
    gpt-5.6 line) were not taken. agentic sends a call with tools and no
    reasoning effort over Chat Completions, and OpenAI's migration notes say
    those models call tools there only at effort ``none`` (gpt-6-luna) or only
    over the Responses API (gpt-6.1-terra, gpt-6.2-sol). gpt-6.2-sol and
    gpt-6.1-terra are also missing from the cost map bundled with the pinned
    litellm. The gpt-5.4 models default to effort ``none`` and run on the
    route agentic already uses for them.

How the replacements differ
    - Effort: the gpt-5.4 models take none/low/medium/high/xhigh, not
      ``minimal`` (gpt-5.4-pro takes no ``none`` either). ``minimal`` is sent
      as ``low``. gpt-5.4, -mini and -nano default to ``none``, so a config
      that sets no effort stops reasoning; the retired reasoning models
      reasoned at medium by default. No effort default is added here.
    - Price per 1M tokens, input / output: gpt-5 $1.25/$10 and o3 $2/$8 ->
      $2.50/$15; gpt-5-mini $0.25/$2 and o3-mini / o4-mini $1.10/$4.40 ->
      $0.75/$4.50; gpt-5-nano $0.05/$0.40 -> $0.20/$1.25; gpt-5-pro $15/$120
      and o3-pro $20/$80 -> $30/$180; gpt-3.5-turbo and gpt-4.1-nano cost
      more as well. o1, o1-pro and the GPT-4 models cost less than before.
    - litellm's live cost map dates gpt-5.4-nano's shutdown to 2027-04-01;
      its entry here must move before then.
"""

from __future__ import annotations

import litellm

_SHUT_DOWN_BY_REPLACEMENT: dict[str, tuple[str, ...]] = {
    # Flagship and o-series reasoning models, and the GPT-4 family.
    "gpt-5.4": (
        "gpt-5",  # 2026-12-11
        "gpt-5-2025-08-07",
        "o3",
        "o3-2025-04-16",
        "o1",  # 2026-10-23
        "o1-2024-12-17",
        "gpt-4",
        "gpt-4-0314",
        "gpt-4-0613",
        "gpt-4-0125-preview",
        "gpt-4-1106-preview",
        "gpt-4-turbo",
        "gpt-4-turbo-2024-04-09",
        "gpt-4-turbo-preview",
        "gpt-4o-2024-05-13",
    ),
    "gpt-5.4-pro": (
        "gpt-5-pro",  # 2026-12-11
        "gpt-5-pro-2025-10-06",
        "o3-pro",
        "o3-pro-2025-06-10",
        "o1-pro",  # 2026-10-23
        "o1-pro-2025-03-19",
    ),
    # Small reasoning models, and GPT-3.5.
    "gpt-5.4-mini": (
        "gpt-5-mini",  # 2026-12-11
        "gpt-5-mini-2025-08-07",
        "o3-mini",  # 2026-10-23
        "o3-mini-2025-01-31",
        "o4-mini",
        "o4-mini-2025-04-16",
        "gpt-3.5-turbo",
        "gpt-3.5-turbo-0125",
        "gpt-3.5-turbo-1106",
        "gpt-3.5-turbo-16k",
    ),
    "gpt-5.4-nano": (
        "gpt-5-nano",  # 2026-12-11
        "gpt-5-nano-2025-08-07",
        "gpt-4.1-nano",  # 2026-10-23
        "gpt-4.1-nano-2025-04-14",
    ),
}

REPLACEMENTS: dict[str, str] = {
    retired: replacement
    for replacement, names in _SHUT_DOWN_BY_REPLACEMENT.items()
    for retired in names
}

# The forms a model name reaches litellm in: bare, provider-prefixed, and
# routed through the Responses bridge (``agentic.llm.routing``).
_OPENAI_FORMS = ("{}", "openai/{}", "openai/responses/{}")

_RESOLVED: dict[str, str] = {
    form.format(retired): form.format(replacement)
    for retired, replacement in REPLACEMENTS.items()
    for form in _OPENAI_FORMS
}


def resolve(model: str) -> str:
    """The model ``model`` runs as: a retired name in any of its OpenAI forms
    (bare, ``openai/``, ``openai/responses/``) becomes its replacement in the
    same form. Every other name, other providers' included, is returned
    unchanged."""
    return _RESOLVED.get(model, model)


def install_aliases() -> None:
    """Add every form of each retired name to ``litellm.model_alias_map``,
    keeping aliases set by anyone else."""
    litellm.model_alias_map.update(_RESOLVED)
