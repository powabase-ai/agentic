"""A model the provider has shut down keeps working through its replacement.

OpenAI shut ``gpt-5-mini`` down on 2026-12-11, with gpt-5, gpt-5-nano,
gpt-5-pro, o3 and o3-pro; o1, o1-pro, o3-mini, o4-mini, gpt-4.1-nano and the
GPT-4 and GPT-3.5 chat models went on 2026-10-23. A call naming one now fails
with a 404. Agents, knowledge-base configs and stored settings that name one
run the gpt-5.4 model of its tier instead (``gpt-5-mini`` runs
``gpt-5.4-mini``).

Two mechanisms, both covered here:

- ``retired_models.resolve`` maps the name before agentic's routing looks up
  what the model accepts (reasoning effort, temperature), so a stored
  ``gpt-5-mini`` config is treated exactly as ``gpt-5.4-mini``.
- litellm's ``model_alias_map`` rewrites the name on the wire.
  ``litellm.completion``, ``acompletion`` and the Router consult it before
  they resolve a provider; ``litellm.responses()`` and ``embedding()`` do
  not.

The defaults in ``agentic.knowledge.model_config`` no longer name a retired
model.
"""

from __future__ import annotations

import asyncio
import json
from unittest.mock import patch

import httpx
import litellm
import pytest

import agentic  # noqa: F401  -- installs the aliases, as any import of agentic does
from agentic import Agent
from agentic.knowledge import model_config
from agentic.knowledge.indexing._pageindex_lib.utils import (
    _llm_completion,
    init_reasoning_effort,
)
from agentic.llm import retired_models
from agentic.llm.retired_models import REPLACEMENTS, install_aliases
from agentic.llm.routing import (
    maybe_route_through_responses,
    normalize_reasoning_effort,
    reasoning_call_kwargs,
    sampling_call_kwargs,
    supported_reasoning_efforts,
)

MESSAGES = [{"role": "user", "content": "x"}]


def test_gpt_5_mini_is_replaced_by_gpt_5_4_mini():
    assert REPLACEMENTS["gpt-5-mini"] == "gpt-5.4-mini"
    assert REPLACEMENTS["gpt-5-mini-2025-08-07"] == "gpt-5.4-mini"


# Every other general-purpose chat model OpenAI shut down on 2026-10-23 or
# 2026-12-11 runs the gpt-5.4 model of its tier: flagship and o-series
# reasoning -> gpt-5.4, pro -> gpt-5.4-pro, small reasoning and gpt-3.5 ->
# gpt-5.4-mini, nano -> gpt-5.4-nano.
@pytest.mark.parametrize(
    "retired, replacement",
    [
        ("gpt-5", "gpt-5.4"),
        ("gpt-5-2025-08-07", "gpt-5.4"),
        ("o3", "gpt-5.4"),
        ("o3-2025-04-16", "gpt-5.4"),
        ("o1", "gpt-5.4"),
        ("o1-2024-12-17", "gpt-5.4"),
        ("gpt-4", "gpt-5.4"),
        ("gpt-4-0613", "gpt-5.4"),
        ("gpt-4-turbo", "gpt-5.4"),
        ("gpt-4-turbo-2024-04-09", "gpt-5.4"),
        ("gpt-4o-2024-05-13", "gpt-5.4"),
        ("gpt-5-pro", "gpt-5.4-pro"),
        ("gpt-5-pro-2025-10-06", "gpt-5.4-pro"),
        ("o3-pro", "gpt-5.4-pro"),
        ("o3-pro-2025-06-10", "gpt-5.4-pro"),
        ("o1-pro", "gpt-5.4-pro"),
        ("o1-pro-2025-03-19", "gpt-5.4-pro"),
        ("o3-mini", "gpt-5.4-mini"),
        ("o3-mini-2025-01-31", "gpt-5.4-mini"),
        ("o4-mini", "gpt-5.4-mini"),
        ("o4-mini-2025-04-16", "gpt-5.4-mini"),
        ("gpt-3.5-turbo", "gpt-5.4-mini"),
        ("gpt-3.5-turbo-0125", "gpt-5.4-mini"),
        ("gpt-5-nano", "gpt-5.4-nano"),
        ("gpt-5-nano-2025-08-07", "gpt-5.4-nano"),
        ("gpt-4.1-nano", "gpt-5.4-nano"),
        ("gpt-4.1-nano-2025-04-14", "gpt-5.4-nano"),
    ],
)
def test_each_shut_down_model_runs_the_gpt_5_4_model_of_its_tier(retired, replacement):
    assert REPLACEMENTS[retired] == replacement


# Names litellm marks shut down that are not general-purpose chat models:
# each has its own successor line and no agentic default or picker names one.
_NOT_MAPPED_MARKERS = ("latest", "codex", "deep-research", "audio", "search", "ft:")


def test_every_chat_model_litellm_marks_shut_down_has_a_replacement():
    """Checked against the cost map bundled with the pinned litellm (the
    suite sets LITELLM_LOCAL_MODEL_COST_MAP), for shut-down dates up to
    2026-12-11, so the set does not move with the calendar."""
    shut_down = {
        name
        for name, entry in litellm.model_cost.items()
        if entry.get("litellm_provider") == "openai"
        and entry.get("mode") in ("chat", "responses")
        and (entry.get("deprecation_date") or "9999") <= "2026-12-11"
        and not any(marker in name for marker in _NOT_MAPPED_MARKERS)
    }
    assert shut_down, "the bundled cost map lists no shut-down models"
    assert sorted(shut_down - set(REPLACEMENTS)) == []


def test_no_replacement_is_itself_retired():
    assert set(REPLACEMENTS.values()) & set(REPLACEMENTS) == set()


@pytest.mark.parametrize(
    "name, target",
    [
        ("o3", "gpt-5.4"),
        ("openai/responses/o3", "openai/responses/gpt-5.4"),
        ("openai/gpt-5-nano", "openai/gpt-5.4-nano"),
        ("openai/responses/gpt-5-pro", "openai/responses/gpt-5.4-pro"),
    ],
)
def test_the_alias_covers_every_retired_model(name, target):
    assert litellm.model_alias_map[name] == target


@pytest.mark.parametrize(
    "name, effort, sent",
    [
        # gpt-5 and gpt-5-nano took "minimal"; their replacements start at
        # "low" (or switch reasoning off at "none").
        ("gpt-5", "minimal", "low"),
        ("gpt-5-nano", "minimal", "low"),
        ("o3", "high", "high"),
        ("o4-mini", "medium", "medium"),
    ],
)
def test_a_retired_reasoning_model_takes_its_replacements_effort(name, effort, sent):
    assert normalize_reasoning_effort(effort, name) == sent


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
    assert sent_models == ["gpt-5.4-mini"]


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


# --- resolve: the name agentic's routing looks a model up under ----------


@pytest.mark.parametrize(
    "name, resolved",
    [
        ("gpt-5-mini", "gpt-5.4-mini"),
        ("openai/gpt-5-mini", "openai/gpt-5.4-mini"),
        ("openai/responses/gpt-5-mini", "openai/responses/gpt-5.4-mini"),
        ("gpt-5-mini-2025-08-07", "gpt-5.4-mini"),
        ("openai/gpt-5-mini-2025-08-07", "openai/gpt-5.4-mini"),
    ],
)
def test_resolve_maps_every_openai_form_to_the_replacement(name, resolved):
    assert retired_models.resolve(name) == resolved


@pytest.mark.parametrize(
    "name",
    [
        "gpt-5.4-mini",
        "openai/responses/gpt-5.4-mini",
        # Other providers serve their own deployments, under their own rules.
        "azure/gpt-5-mini",
        "openrouter/openai/gpt-5-mini",
        "claude-opus-5-5",
        "gpt-5-mini-something-else",
    ],
)
def test_resolve_leaves_every_other_name_alone(name):
    assert retired_models.resolve(name) == name


# --- routing treats a retired name exactly as its replacement -------------


@pytest.mark.parametrize(
    "name", ["gpt-5-mini", "openai/gpt-5-mini", "openai/responses/gpt-5-mini"]
)
def test_a_retired_name_takes_the_replacements_effort_levels(name):
    assert supported_reasoning_efforts(name) == supported_reasoning_efforts(
        "gpt-5.4-mini"
    )
    assert supported_reasoning_efforts(name) == frozenset(
        {"none", "low", "medium", "high", "xhigh"}
    )


@pytest.mark.parametrize(
    "effort, sent",
    [
        # gpt-5.4-mini can switch reasoning off; gpt-5-mini could not.
        ("none", "none"),
        # gpt-5.4-mini has no "minimal" level.
        ("minimal", "low"),
        ("xhigh", "xhigh"),
    ],
)
def test_a_retired_name_normalizes_effort_as_the_replacement(effort, sent):
    assert normalize_reasoning_effort(effort, "gpt-5-mini") == sent
    assert reasoning_call_kwargs(effort, "openai/responses/gpt-5-mini") == {
        "extra_body": {"reasoning": {"effort": sent}}
    }


def test_a_retired_name_at_effort_none_stays_off_the_responses_route():
    # The name is kept; litellm's alias swaps it on the wire.
    assert maybe_route_through_responses("gpt-5-mini", "none") == "gpt-5-mini"
    assert (
        maybe_route_through_responses("gpt-5-mini", "minimal")
        == "openai/responses/gpt-5-mini"
    )


def test_a_retired_name_takes_a_temperature_where_the_replacement_does():
    assert sampling_call_kwargs("gpt-5-mini", 0.3, "none") == {"temperature": 0.3}
    assert sampling_call_kwargs("gpt-5-mini", 0.3, "minimal") == {}


# --- on the wire -----------------------------------------------------------
# Intercepted at httpx's send, below litellm's HTTP handler and the OpenAI
# SDK, as tests/agent/test_new_model_requests.py does. No network.


class _Captured(Exception):
    pass


@pytest.fixture
def sent_requests():
    """(url, body) of every model call, each failed once recorded."""
    sent: list[tuple[str, dict]] = []

    def send(self, request, *args, **kwargs):
        # Model calls only; the agent's context-window lookup also GETs a
        # model registry.
        if request.method == "POST":
            sent.append((str(request.url), json.loads(request.content or b"{}")))
        raise _Captured(str(request.url))

    async def asend(self, request, *args, **kwargs):
        return send(self, request)

    with (
        patch.object(httpx.Client, "send", send),
        patch.object(httpx.AsyncClient, "send", asend),
    ):
        yield sent


def _run_agent(model, effort):
    agent = Agent(
        model=model,
        system_prompt="test",
        api_key="sk-test",
        temperature=0.3,
        reasoning_effort=effort,
    )
    try:
        agent.run("hi")
    except Exception:
        pass


def test_an_agent_at_effort_none_runs_the_replacement_with_reasoning_off(
    sent_requests,
):
    _run_agent("gpt-5-mini", "none")

    url, body = sent_requests[0]
    assert url.endswith("/chat/completions")
    assert body["model"] == "gpt-5.4-mini"
    assert body["reasoning_effort"] == "none"
    # gpt-5.4-mini takes a temperature with reasoning off.
    assert body["temperature"] == 0.3


def test_an_agent_at_effort_minimal_runs_the_replacement_at_its_weakest_level(
    sent_requests,
):
    _run_agent("gpt-5-mini", "minimal")

    url, body = sent_requests[0]
    assert url.endswith("/v1/responses")
    assert body["model"] == "gpt-5.4-mini"
    assert body["reasoning"]["effort"] == "low"
    # ...and refuses one while reasoning.
    assert "temperature" not in body


def _run_kb_call(model, effort, monkeypatch):
    # Knowledge-base calls take the deployment's key from the environment.
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    init_reasoning_effort(effort)
    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(_llm_completion(model=model, prompt="hi"))
    except Exception:
        pass
    finally:
        loop.close()
        init_reasoning_effort(None)


@pytest.mark.parametrize("model", ["gpt-5-mini", "openai/gpt-5-mini"])
def test_a_kb_call_at_effort_none_runs_the_replacement_with_reasoning_off(
    sent_requests, model, monkeypatch
):
    _run_kb_call(model, "none", monkeypatch)

    url, body = sent_requests[0]
    assert url.endswith("/chat/completions")
    assert body["model"] == "gpt-5.4-mini"
    assert body["reasoning_effort"] == "none"


@pytest.mark.parametrize("model", ["gpt-5-mini", "openai/gpt-5-mini"])
def test_a_kb_call_at_effort_minimal_runs_the_replacement_at_its_weakest_level(
    sent_requests, model, monkeypatch
):
    _run_kb_call(model, "minimal", monkeypatch)

    url, body = sent_requests[0]
    assert url.endswith("/v1/responses")
    assert body["model"] == "gpt-5.4-mini"
    assert body["reasoning"]["effort"] == "low"


# --- the rest of agentic looks a retired name up as its replacement -------
# Context window, output ceiling, structured output, parallel tool calls and
# the agent's effort precheck all read litellm's model map; a retired name
# must get the replacement's entry there, not the shut-down model's.


def test_context_window_is_the_replacements():
    from agentic.agent import model_registry

    with patch.object(model_registry, "_openrouter_registry", return_value={}):
        assert model_registry.resolve_context_window(
            "gpt-4"
        ) == model_registry.resolve_context_window("gpt-5.4")


def test_compaction_output_ceiling_is_the_replacements():
    from agentic.agent.compaction import _model_output_ceiling

    assert _model_output_ceiling("gpt-4") == _model_output_ceiling("gpt-5.4")


def test_parallel_tool_calls_follow_the_replacement():
    from agentic.llm.routing import supports_parallel_tool_calls

    assert supports_parallel_tool_calls("gpt-5.4-mini") is True
    assert supports_parallel_tool_calls("o4-mini") is True
    assert supports_parallel_tool_calls("openai/responses/o3-mini") is True


def test_the_agent_keeps_the_effort_asked_for_on_a_retired_name():
    # gpt-4 never reasoned; gpt-5.4, which it runs as, does.
    agent = Agent(model="gpt-4", reasoning_effort="low")
    assert agent._effort_cache["gpt-4"] == "low"


def test_doc2json_asks_a_retired_name_for_structured_output(monkeypatch):
    from types import SimpleNamespace

    from agentic.knowledge.indexing import doc2json

    formats: list[dict] = []

    async def fake_acompletion(**kwargs):
        formats.append(kwargs["response_format"])
        message = SimpleNamespace(content='{"summary": "s", "extraction": {}}')
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)

    monkeypatch.setattr(doc2json.litellm, "acompletion", fake_acompletion)
    algorithm = doc2json.Doc2JSONAlgorithm(model="gpt-4")
    schema = {"title": {"type": "string"}}
    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(
            algorithm._process_window("text", 0, 1, schema, {}, model="gpt-4")
        )
    finally:
        loop.close()
    assert [f["type"] for f in formats] == ["json_schema"]
