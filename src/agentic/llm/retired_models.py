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

gpt-5-mini -> gpt-5.4-mini
    OpenAI shut gpt-5-mini down on 2026-12-11. The project's maintainers
    chose gpt-5.4-mini as its replacement; litellm's model map lists a
    different successor (gpt-6.1-terra), which was deliberately not taken.
    The two models differ:

    - gpt-5.4-mini's default reasoning effort is ``none``; gpt-5-mini
      reasoned at OpenAI's default (medium). A config that sets no effort
      therefore stops reasoning. No effort default is added here.
    - gpt-5.4-mini takes none/low/medium/high/xhigh, not ``minimal``:
      ``minimal`` is sent as ``low``, and ``none`` now switches reasoning
      off instead of becoming ``minimal``.
    - It costs about 3x per input token and 2.25x per output token
      ($0.75 / $4.50 vs $0.25 / $2.00 per 1M).
"""

from __future__ import annotations

import litellm

# OpenAI shut gpt-5-mini down on 2026-12-11.
REPLACEMENTS: dict[str, str] = {
    "gpt-5-mini": "gpt-5.4-mini",
    "gpt-5-mini-2025-08-07": "gpt-5.4-mini",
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
