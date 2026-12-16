"""Models a provider has shut down, and the model each one now runs as.

A call naming a shut-down model fails at the provider (OpenAI answers 404).
Agents, knowledge-base configs and stored settings keep the name they were
saved with, so the name is mapped instead: ``install_aliases`` adds each
entry to litellm's ``model_alias_map``, which ``litellm.completion`` and
``litellm.acompletion`` consult before resolving a provider. The map is
installed when ``agentic`` is imported (``agentic.llm.setup``), so it covers
every litellm call in the process, the host's own included.

Cost is unaffected by the mapping: litellm prices a call from the model it
sent.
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


def install_aliases() -> None:
    """Add every form of each retired name to ``litellm.model_alias_map``,
    keeping aliases set by anyone else."""
    for retired, replacement in REPLACEMENTS.items():
        for form in _OPENAI_FORMS:
            litellm.model_alias_map[form.format(retired)] = form.format(replacement)
