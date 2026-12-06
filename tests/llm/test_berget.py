"""Berget AI: the `berget` provider agentic adds to litellm's openai_like
registry, and the two Berget models it registers (agentic/llm/setup.py).

The registry's provider table is private litellm state, so these tests pin
the behaviour agentic relies on: a litellm upgrade that moves or changes it
fails here, not in production. Every HTTP request is intercepted at
``httpx.Client.send`` / ``httpx.AsyncClient.send``. No network.
"""

import copy
import importlib
import json
import logging
import subprocess
import sys
from unittest.mock import patch

import httpx
import litellm
import pytest

from agentic import Agent
from agentic.agent.agent import _reasoning_source
from agentic.agent.cache import uses_explicit_cache_breakpoints
from agentic.agent.output import AgentOutput
from agentic.agent.tools import BuiltinTool
from agentic.execution.status import ExecutionStatus
from agentic.llm import setup
from agentic.llm.routing import (
    reasoning_call_kwargs,
    sampling_call_kwargs,
    supported_reasoning_efforts,
)
from agentic.llm.setup import (
    BERGET_API_BASE_DEFAULT,
    BERGET_MODEL_IDS,
    BERGET_PROVIDER,
    BERGET_REASONING_EFFORT_LEVELS,
)

GLM = "berget/zai-org/GLM-5.3-Flash"
KIMI = "berget/moonshotai/Kimi-K3.1-Pro"

# The context windows Berget's context_length_exceeded error states: GLM's in
# full, Kimi's (327680) less a margin.
_CONTEXT = {GLM: 1_048_576, KIMI: 320_000}

# The reasoning_effort values Berget accepts on both models (verified live).
_BERGET_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")

# USD per token: Berget's EUR list price per 1M tokens x 1.17 / 1M.
_PRICES = {
    GLM: {"in": 0.2925e-6, "cached": 0.2925e-6, "out": 0.585e-6},
    KIMI: {"in": 3.51e-6, "cached": 1.053e-6, "out": 11.70e-6},
}


@pytest.fixture(autouse=True)
def _berget_env(monkeypatch):
    monkeypatch.setenv("BERGET_API_KEY", "sk-berget-test")
    monkeypatch.delenv("BERGET_API_BASE", raising=False)


@pytest.fixture
def restore_berget_registrations():
    """Snapshot the berget provider entry and model entries; restore them,
    then reload agentic.llm.setup so its module state (e.g.
    BERGET_PROVIDER_REGISTERED) matches the restored registry again."""
    from litellm.llms.openai_like.json_loader import JSONProviderRegistry

    provider = JSONProviderRegistry._providers.get(BERGET_PROVIDER)
    models = {m: litellm.model_cost.get(m) for m in BERGET_MODEL_IDS}
    yield
    if provider is None:
        JSONProviderRegistry._providers.pop(BERGET_PROVIDER, None)
    else:
        JSONProviderRegistry._providers[BERGET_PROVIDER] = provider
    for model, entry in models.items():
        if entry is None:
            litellm.model_cost.pop(model, None)
        else:
            litellm.model_cost[model] = entry
    if hasattr(litellm.get_model_info, "cache_clear"):
        litellm.get_model_info.cache_clear()
    importlib.reload(setup)


# ===== Registration =====


def test_exports():
    assert BERGET_PROVIDER == "berget"
    assert BERGET_API_BASE_DEFAULT == "https://api.berget.ai/v1"
    assert BERGET_MODEL_IDS == (GLM, KIMI)
    assert BERGET_REASONING_EFFORT_LEVELS == _BERGET_EFFORTS
    assert setup.BERGET_PROVIDER_REGISTERED is True


@pytest.mark.parametrize("model", [GLM, KIMI])
def test_get_llm_provider_resolves_berget(model):
    bare, provider, _, api_base = litellm.get_llm_provider(model)

    assert provider == "berget"
    assert bare == model.removeprefix("berget/")
    assert api_base == "https://api.berget.ai/v1"


def test_berget_api_base_env_overrides_the_default(monkeypatch):
    monkeypatch.setenv("BERGET_API_BASE", "https://berget.example/v1")

    assert litellm.get_llm_provider(GLM)[3] == "https://berget.example/v1"


@pytest.mark.parametrize("model", [GLM, KIMI])
def test_model_info_and_capabilities(model):
    info = litellm.get_model_info(model)

    assert info["litellm_provider"] == "berget"
    assert info["max_input_tokens"] == _CONTEXT[model]
    assert info["max_output_tokens"] == 64_000
    assert info["input_cost_per_token"] == pytest.approx(_PRICES[model]["in"])
    assert info["cache_read_input_token_cost"] == pytest.approx(
        _PRICES[model]["cached"]
    )
    assert info["output_cost_per_token"] == pytest.approx(_PRICES[model]["out"])
    assert litellm.supports_reasoning(model=model) is True
    assert litellm.supports_function_calling(model=model) is True
    assert litellm.supports_vision(model=model) is True


@pytest.mark.parametrize("model", [GLM, KIMI])
def test_completion_cost(model):
    response = litellm.ModelResponse(
        model=model.removeprefix("berget/"),
        choices=[{"message": {"role": "assistant", "content": "hi"}}],
        usage={"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000},
    )

    cost = litellm.completion_cost(
        completion_response=response, model=model, custom_llm_provider="berget"
    )

    assert cost == pytest.approx(
        _PRICES[model]["in"] * 1e6 + _PRICES[model]["out"] * 1e6
    )


@pytest.mark.parametrize("model", [GLM, KIMI])
def test_context_window_resolves(model):
    from agentic.agent import model_registry

    with patch.object(model_registry, "_openrouter_registry", return_value={}):
        assert model_registry.resolve_context_window(model) == _CONTEXT[model]


def test_registration_never_overrides_an_existing_provider_entry(
    restore_berget_registrations,
):
    """A litellm release that ships `berget` itself keeps its own entry."""
    from litellm.llms.openai_like.json_loader import (
        JSONProviderRegistry,
        SimpleProviderConfig,
    )

    theirs = SimpleProviderConfig(
        "berget", {"base_url": "https://theirs.example/v1", "api_key_env": "X"}
    )
    JSONProviderRegistry._providers["berget"] = theirs
    importlib.reload(setup)

    assert JSONProviderRegistry._providers["berget"] is theirs


def test_registration_never_overrides_an_existing_model_entry(
    restore_berget_registrations,
):
    sentinel = {"litellm_provider": "berget", "mode": "chat", "sentinel": True}
    expected = copy.deepcopy(sentinel)
    litellm.model_cost[GLM] = sentinel
    importlib.reload(setup)

    assert litellm.model_cost[GLM] == expected


def test_registration_is_idempotent(restore_berget_registrations):
    from litellm.llms.openai_like.json_loader import JSONProviderRegistry

    before = JSONProviderRegistry._providers["berget"]
    entries = {m: copy.deepcopy(litellm.model_cost[m]) for m in BERGET_MODEL_IDS}
    importlib.reload(setup)

    assert JSONProviderRegistry._providers["berget"] is before
    assert {m: litellm.model_cost[m] for m in BERGET_MODEL_IDS} == entries


def test_model_entries_share_no_mutable_state_with_litellm():
    """Mutating what agentic exports can't change litellm's live entries,
    and one model's entry can't change the other's."""
    glm, kimi = litellm.model_cost[GLM], litellm.model_cost[KIMI]

    assert glm is not setup.BERGET_MODELS[GLM]
    assert kimi is not setup.BERGET_MODELS[KIMI]
    assert glm is not kimi
    for entry in (glm, kimi, *setup.BERGET_MODELS.values()):
        assert isinstance(entry["reasoning_effort_levels"], tuple)

    setup.BERGET_MODELS[GLM]["max_input_tokens"] = 1
    try:
        assert litellm.model_cost[GLM]["max_input_tokens"] == _CONTEXT[GLM]
    finally:
        setup.BERGET_MODELS[GLM]["max_input_tokens"] = _CONTEXT[GLM]


def test_a_failed_provider_registration_registers_no_models(
    restore_berget_registrations,
):
    """Without the provider, berget/ ids can't be called, so litellm's model
    map must not describe them either (validators would accept them)."""
    for model in BERGET_MODEL_IDS:
        litellm.model_cost.pop(model, None)
    from litellm.llms.openai_like.json_loader import JSONProviderRegistry

    JSONProviderRegistry._providers.pop(BERGET_PROVIDER, None)
    # Undone when the block exits, even on a failure, so the fixture's
    # reload registers berget again.
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, "litellm.llms.openai_like.json_loader", None)
        importlib.reload(setup)

    assert setup.BERGET_PROVIDER_REGISTERED is False
    for model in BERGET_MODEL_IDS:
        assert model not in litellm.model_cost


def test_a_missing_registry_warns_instead_of_failing(monkeypatch, caplog):
    """A litellm that moved the openai_like registry must not break
    `import agentic`; only berget/ ids stop resolving."""
    monkeypatch.setitem(sys.modules, "litellm.llms.openai_like.json_loader", None)

    with caplog.at_level(logging.WARNING, logger="agentic.llm.setup"):
        registered = setup._register_berget_provider()

    assert registered is False
    assert "berget_provider_not_registered" in caplog.text


def test_fresh_import_registers_berget_on_the_bundled_map():
    """In a fresh interpreter on litellm's bundled cost map (no live
    download), `import agentic` alone makes the Berget ids usable, and prints
    nothing."""
    code = (
        "import os; os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] = 'True'; "
        "import litellm; import agentic; "
        f"m = {KIMI!r}; "
        "assert litellm.get_llm_provider(m)[1] == 'berget'; "
        "assert litellm.supports_reasoning(model=m) is True; "
        "assert litellm.get_model_info(m)['max_input_tokens'] == 320000; "
        f"assert litellm.get_model_info({GLM!r})['max_input_tokens'] == 1048576"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout == ""


# ===== How agentic treats a Berget model =====


@pytest.mark.parametrize("model", [GLM, KIMI])
def test_no_anthropic_cache_breakpoints(model):
    assert uses_explicit_cache_breakpoints(model) is False


def test_reasoning_source_is_berget():
    """A fallback from Berget to another provider drops replayed reasoning."""
    assert _reasoning_source(GLM) == "berget"
    assert _reasoning_source(KIMI) == "berget"


@pytest.mark.parametrize("model", [GLM, KIMI])
def test_reasoning_effort_ladder_is_what_berget_accepts(model):
    assert supported_reasoning_efforts(model) == frozenset(_BERGET_EFFORTS)


@pytest.mark.parametrize("model", [GLM, KIMI])
@pytest.mark.parametrize("effort", _BERGET_EFFORTS)
def test_reasoning_effort_is_sent_as_requested_and_allow_listed(model, effort):
    """Every level Berget accepts goes out unchanged (no medium->high, no
    max/xhigh->high); litellm drops reasoning_effort for a provider it has no
    param list for, so it is sent with an allow-list."""
    assert reasoning_call_kwargs(effort, model) == {
        "reasoning_effort": effort,
        "allowed_openai_params": ["reasoning_effort"],
    }


def test_an_unregistered_berget_model_gets_no_forced_effort():
    """A berget/ id litellm's map doesn't describe may not reason: no
    allow-list, so drop_params drops the effort instead of sending it."""
    model = "berget/foo/bar"
    kwargs = reasoning_call_kwargs("high", model)

    assert "allowed_openai_params" not in kwargs
    sent, (p1, p2) = _intercept(model)
    with p1, p2:
        litellm.completion(
            model=model,
            messages=[{"role": "user", "content": "hi"}],
            drop_params=True,
            **kwargs,
        )

    assert "reasoning_effort" not in json.loads(sent[0].content)


def test_a_berget_model_without_declared_levels_gets_no_effort():
    """A berget/ id whose entry says it reasons but declares no levels gets
    no effort: litellm checks none for an openai_like provider, so it would
    go out unchecked."""
    model = "berget/foo/reasoner"
    litellm.model_cost[model] = {
        "litellm_provider": "berget",
        "mode": "chat",
        "supports_reasoning": True,
    }
    if hasattr(litellm.get_model_info, "cache_clear"):
        litellm.get_model_info.cache_clear()
    try:
        assert reasoning_call_kwargs("xhigh", model) == {}
    finally:
        litellm.model_cost.pop(model, None)
        if hasattr(litellm.get_model_info, "cache_clear"):
            litellm.get_model_info.cache_clear()


def test_other_providers_get_no_allow_list():
    assert reasoning_call_kwargs("high", "openrouter/moonshotai/kimi-k3") == {
        "reasoning_effort": "high"
    }


@pytest.mark.parametrize("model", [GLM, KIMI])
def test_temperature_is_kept(model):
    assert sampling_call_kwargs(model, 0.3, "high") == {"temperature": 0.3}


# ===== What goes over the wire =====


def _chat_completion(model: str) -> dict:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": model.removeprefix("berget/"),
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": "hello",
                    "reasoning_content": "thinking",
                },
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def _intercept(model: str):
    """Patches answering every POST with a chat completion; records them."""
    sent: list[httpx.Request] = []

    def send(self, request, *args, **kwargs):
        if request.method == "POST":
            sent.append(request)
        return httpx.Response(200, json=_chat_completion(model), request=request)

    async def asend(self, request, *args, **kwargs):
        return send(self, request)

    return sent, (
        patch.object(httpx.Client, "send", send),
        patch.object(httpx.AsyncClient, "send", asend),
    )


@pytest.mark.parametrize("model", [GLM, KIMI])
def test_completion_goes_to_berget_with_the_bearer_key(model):
    sent, (p1, p2) = _intercept(model)
    with p1, p2:
        response = litellm.completion(
            model=model,
            messages=[{"role": "user", "content": "hi"}],
            **reasoning_call_kwargs("high", model),
        )

    request = sent[0]
    body = json.loads(request.content)
    assert str(request.url) == "https://api.berget.ai/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer sk-berget-test"
    assert body["model"] == model.removeprefix("berget/")
    assert body["reasoning_effort"] == "high"
    assert response.choices[0].message.content == "hello"
    assert response.choices[0].message.reasoning_content == "thinking"
    assert litellm.completion_cost(response) == pytest.approx(
        10 * _PRICES[model]["in"] + 5 * _PRICES[model]["out"]
    )


def test_completion_honours_berget_api_base(monkeypatch):
    monkeypatch.setenv("BERGET_API_BASE", "https://berget.example/v1")
    sent, (p1, p2) = _intercept(GLM)
    with p1, p2:
        litellm.completion(model=GLM, messages=[{"role": "user", "content": "hi"}])

    assert str(sent[0].url) == "https://berget.example/v1/chat/completions"


def test_an_explicit_api_key_wins_over_the_env():
    """BYOK: the key the caller passes is the one sent."""
    sent, (p1, p2) = _intercept(GLM)
    with p1, p2:
        litellm.completion(
            model=GLM, messages=[{"role": "user", "content": "hi"}], api_key="sk-byok"
        )

    assert sent[0].headers["authorization"] == "Bearer sk-byok"


def _echo_tool() -> BuiltinTool:
    return BuiltinTool(
        name="echo",
        description="echo",
        input_schema={"type": "object", "properties": {}},
        handler=lambda args, ctx: "ok",
    )


def _assert_agent_request(
    request: httpx.Request,
    model: str,
    *,
    tools: list[str] | None = None,
    effort: str | None = "high",
) -> None:
    body = json.loads(request.content)
    assert str(request.url) == "https://api.berget.ai/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer sk-berget-test"
    assert body["model"] == model.removeprefix("berget/")
    assert body.get("reasoning_effort") == effort
    assert body["temperature"] == 0.3
    if tools is not None:
        assert [t["function"]["name"] for t in body["tools"]] == tools
    assert "cache_control" not in request.content.decode()


def _agent(model: str) -> Agent:
    return Agent(
        model=model, system_prompt="test", temperature=0.3, reasoning_effort="high"
    )


@pytest.mark.parametrize("model", [GLM, KIMI])
def test_agent_run(model):
    sent, (p1, p2) = _intercept(model)
    with p1, p2:
        output = _agent(model).run("hi", tools={"echo": _echo_tool()})

    assert output.content == "hello"
    _assert_agent_request(sent[0], model, tools=["echo"])


def _sse_body(model: str) -> bytes:
    """A Berget-shaped chat.completion.chunk stream: reasoning_content
    deltas, then content deltas, then a usage chunk, then [DONE]."""
    bare = model.removeprefix("berget/")

    def chunk(delta: dict, finish_reason: str | None = None, **extra) -> dict:
        return {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": bare,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
            **extra,
        }

    events = [
        chunk({"role": "assistant", "reasoning_content": "think"}),
        chunk({"reasoning_content": "ing"}),
        chunk({"content": "hel"}),
        chunk({"content": "lo"}),
        chunk({}, "stop"),
        {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": bare,
            "choices": [],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        },
    ]
    lines = [f"data: {json.dumps(event)}\n\n" for event in events]
    return ("".join(lines) + "data: [DONE]\n\n").encode()


def test_agent_stream():
    sent: list[httpx.Request] = []

    def send(self, request, *args, **kwargs):
        sent.append(request)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse_body(KIMI),
            request=request,
        )

    reasoning: list[str] = []
    chunks: list[str] = []
    with patch.object(httpx.Client, "send", send):
        stream = _agent(KIMI).stream("hi", on_reasoning_delta=reasoning.append)
        while True:
            try:
                chunks.append(next(stream))
            except StopIteration as stop:
                output = stop.value
                break

    assert isinstance(output, AgentOutput)
    assert output.status == ExecutionStatus.COMPLETED, output.error
    assert chunks == ["hel", "lo"]
    assert output.content == "hello"
    assert "".join(reasoning) == "thinking"
    assert output.usage["prompt_tokens"] == 10
    assert output.usage["completion_tokens"] == 5
    body = json.loads(sent[0].content)
    assert body["stream"] is True
    _assert_agent_request(sent[0], KIMI)


@pytest.mark.asyncio
async def test_agent_arun():
    sent, (p1, p2) = _intercept(GLM)
    with p1, p2:
        output = await _agent(GLM).arun("hi")

    assert output.content == "hello"
    # arun is a single plain completion: it sends no reasoning settings for
    # any model.
    _assert_agent_request(sent[0], GLM, effort=None)
