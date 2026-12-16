"""A model the provider has shut down keeps working through its replacement.

OpenAI shut ``gpt-5-mini`` down on 2026-12-11: a call naming it now fails
with a 404. Agents, knowledge-base configs and stored settings that name it
are mapped to ``gpt-5.4-mini`` in litellm's ``model_alias_map``, which every
``litellm.completion`` / ``acompletion`` consults before it resolves a
provider. The defaults in ``agentic.knowledge.model_config`` no longer name a
retired model.
"""

from __future__ import annotations

import asyncio

import litellm
import pytest

import agentic  # noqa: F401  -- installs the aliases, as any import of agentic does
from agentic.knowledge import model_config
from agentic.llm import retired_models
from agentic.llm.retired_models import REPLACEMENTS, install_aliases

MESSAGES = [{"role": "user", "content": "x"}]


def test_gpt_5_mini_is_replaced_by_gpt_5_4_mini():
    assert REPLACEMENTS["gpt-5-mini"] == "gpt-5.4-mini"
    assert REPLACEMENTS["gpt-5-mini-2025-08-07"] == "gpt-5.4-mini"


@pytest.mark.parametrize(
    "name, target",
    [
        ("gpt-5-mini", "gpt-5.4-mini"),
        ("openai/gpt-5-mini", "openai/gpt-5.4-mini"),
        # What agentic's routing sends a reasoning call as.
        ("openai/responses/gpt-5-mini", "openai/responses/gpt-5.4-mini"),
        ("gpt-5-mini-2025-08-07", "gpt-5.4-mini"),
        ("openai/responses/gpt-5-mini-2025-08-07", "openai/responses/gpt-5.4-mini"),
    ],
)
def test_importing_agentic_installs_every_form_of_the_alias(name, target):
    assert litellm.model_alias_map[name] == target


def test_installing_keeps_aliases_set_by_others(monkeypatch):
    monkeypatch.setattr(litellm, "model_alias_map", {"mine": "theirs"})
    install_aliases()
    assert litellm.model_alias_map["mine"] == "theirs"
    assert litellm.model_alias_map["gpt-5-mini"] == "gpt-5.4-mini"


@pytest.fixture
def sent_models():
    """The model each litellm call actually goes out with."""
    sent: list[str] = []

    class _Recorder(litellm.integrations.custom_logger.CustomLogger):
        def log_pre_api_call(self, model, messages, kwargs):
            sent.append(model)

    previous = litellm.callbacks
    litellm.callbacks = [_Recorder()]
    yield sent
    litellm.callbacks = previous


@pytest.mark.parametrize("name", ["gpt-5-mini", "openai/responses/gpt-5-mini"])
def test_a_call_naming_the_retired_model_runs_the_replacement(sent_models, name):
    response = litellm.completion(model=name, messages=MESSAGES, mock_response="ok")
    assert response.model == "gpt-5.4-mini"
    assert sent_models == ["gpt-5.4-mini"]


def test_an_async_call_runs_the_replacement_too(sent_models):
    # A private loop: asyncio.run would leave no current loop behind, which
    # later tests that call asyncio.get_event_loop() depend on.
    loop = asyncio.new_event_loop()
    try:
        response = loop.run_until_complete(
            litellm.acompletion(
                model="gpt-5-mini", messages=MESSAGES, mock_response="ok"
            )
        )
    finally:
        loop.close()
    assert response.model == "gpt-5.4-mini"


def test_a_model_still_offered_is_left_alone(sent_models):
    litellm.completion(model="gpt-5.4-mini", messages=MESSAGES, mock_response="ok")
    assert sent_models == ["gpt-5.4-mini"]


def test_the_replacements_are_known_to_litellm():
    """Cost, reasoning support and max tokens come from litellm's model map."""
    for target in set(REPLACEMENTS.values()):
        assert target in litellm.model_cost, target


def test_no_default_names_a_retired_model():
    defaults = {
        name: value
        for name, value in vars(model_config).items()
        if name.isupper() and isinstance(value, str)
    }
    retired = [
        name for name, value in defaults.items() if value in retired_models.REPLACEMENTS
    ]
    assert retired == []
