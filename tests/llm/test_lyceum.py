"""Lyceum: the `lyceum` provider agentic adds to litellm's openai_like
registry, and the three Lyceum models it registers (agentic/llm/setup.py).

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
import textwrap
from unittest.mock import patch

import httpx
import litellm
import pytest

from agentic import Agent
from agentic.agent.agent import _reasoning_source
from agentic.agent.cache import uses_explicit_cache_breakpoints
from agentic.agent.errors import classify_error, is_request_too_large
from agentic.agent.output import AgentOutput
from agentic.agent.tools import BuiltinTool
from agentic.execution.context import ExecutionContext
from agentic.execution.status import ExecutionStatus
from agentic.llm import setup
from agentic.llm.routing import (
    normalize_reasoning_effort,
    reasoning_call_kwargs,
    sampling_call_kwargs,
    supported_reasoning_efforts,
)
from agentic.llm.setup import (
    LYCEUM_API_BASE_DEFAULT,
    LYCEUM_KIMI_REASONING_EFFORT_LEVELS,
    LYCEUM_MODEL_IDS,
    LYCEUM_PROVIDER,
    LYCEUM_REASONING_EFFORT_LEVELS,
    OPENAI_LIKE_PROVIDERS,
)

KIMI = "lyceum/moonshotai/kimi-k3.1-pro"
GLM = "lyceum/z-ai/glm-5.3"
FLASH = "lyceum/z-ai/glm-5.3-flash"
MODELS = [KIMI, GLM, FLASH]

API_BASE = "https://api.lyceum.technology/openai/v1"

# What the API enforces (measured on GLM-5.3 Flash), not the 1048576 of
# Lyceum's model list.
_CONTEXT = 1_000_000

_ALL_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
# Kimi K3.1 Pro on Lyceum answers `minimal` and `xhigh` with HTTP 400.
_KIMI_EFFORTS = ("none", "low", "medium", "high", "max")
_EFFORTS = {KIMI: _KIMI_EFFORTS, GLM: _ALL_EFFORTS, FLASH: _ALL_EFFORTS}

# USD per token: Lyceum's USD list price per 1M tokens / 1M.
_PRICES = {
    KIMI: {"in": 2.00e-6, "cached": 0.20e-6, "out": 10.00e-6},
    GLM: {"in": 1.40e-6, "cached": 0.26e-6, "out": 4.40e-6},
    FLASH: {"in": 0.20e-6, "cached": 0.05e-6, "out": 0.50e-6},
}

# Lyceum's answer to a prompt over the context window, verbatim (HTTP 400,
# measured 2026-12-06 with a 1056001-token prompt to GLM-5.3 Flash).
_OVERFLOW_BODY = {
    "error": {
        "message": (
            "This conversation (1,056,001 tokens) exceeds the model's context "
            "window (1,000,000 tokens). Please reduce the conversation length "
            "or switch to a model with a larger context window."
        ),
        "type": "bad_request_error",
        "param": None,
    }
}


@pytest.fixture(autouse=True)
def _lyceum_env(monkeypatch):
    monkeypatch.setenv("LYCEUM_API_KEY", "lk-lyceum-test")
    monkeypatch.delenv("LYCEUM_API_BASE", raising=False)


@pytest.fixture
def restore_lyceum_registrations():
    """Snapshot the lyceum provider entry and model entries; restore them,
    then reload agentic.llm.setup so its module state (e.g.
    LYCEUM_PROVIDER_REGISTERED) matches the restored registry again."""
    from litellm.llms.openai_like.json_loader import JSONProviderRegistry

    provider = JSONProviderRegistry._providers.get(LYCEUM_PROVIDER)
    models = {m: litellm.model_cost.get(m) for m in LYCEUM_MODEL_IDS}
    yield
    if provider is None:
        JSONProviderRegistry._providers.pop(LYCEUM_PROVIDER, None)
    else:
        JSONProviderRegistry._providers[LYCEUM_PROVIDER] = provider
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
    assert LYCEUM_PROVIDER == "lyceum"
    assert LYCEUM_API_BASE_DEFAULT == API_BASE
    assert LYCEUM_MODEL_IDS == (KIMI, GLM, FLASH)
    assert LYCEUM_REASONING_EFFORT_LEVELS == _ALL_EFFORTS
    assert LYCEUM_KIMI_REASONING_EFFORT_LEVELS == _KIMI_EFFORTS
    assert setup.LYCEUM_PROVIDER_REGISTERED is True
    assert OPENAI_LIKE_PROVIDERS == {"berget", "lyceum"}


@pytest.mark.parametrize("model", MODELS)
def test_get_llm_provider_resolves_lyceum(model):
    bare, provider, _, api_base = litellm.get_llm_provider(model)

    assert provider == "lyceum"
    assert bare == model.removeprefix("lyceum/")
    assert api_base == API_BASE


def test_lyceum_api_base_env_overrides_the_default(monkeypatch):
    monkeypatch.setenv("LYCEUM_API_BASE", "https://lyceum.example/v1")

    assert litellm.get_llm_provider(GLM)[3] == "https://lyceum.example/v1"


@pytest.mark.parametrize("model", MODELS)
def test_model_info_and_capabilities(model):
    info = litellm.get_model_info(model)

    assert info["litellm_provider"] == "lyceum"
    assert info["max_input_tokens"] == _CONTEXT
    assert info["max_output_tokens"] == 65_536
    assert info["max_tokens"] == 65_536
    assert info["supports_tool_choice"] is True
    assert info["input_cost_per_token"] == pytest.approx(_PRICES[model]["in"])
    assert info["cache_read_input_token_cost"] == pytest.approx(
        _PRICES[model]["cached"]
    )
    assert info["output_cost_per_token"] == pytest.approx(_PRICES[model]["out"])
    assert litellm.supports_reasoning(model=model) is True
    assert litellm.supports_function_calling(model=model) is True


def test_glm_5_3_is_text_only():
    """An image part sent to GLM-5.3 is rejected with HTTP 400."""
    assert litellm.supports_vision(model=GLM) is False
    assert litellm.supports_vision(model=KIMI) is True
    assert litellm.supports_vision(model=FLASH) is True


@pytest.mark.parametrize("model", MODELS)
def test_completion_cost(model):
    response = litellm.ModelResponse(
        model=model.removeprefix("lyceum/"),
        choices=[{"message": {"role": "assistant", "content": "hi"}}],
        usage={"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000},
    )

    cost = litellm.completion_cost(
        completion_response=response, model=model, custom_llm_provider="lyceum"
    )

    assert cost == pytest.approx(
        _PRICES[model]["in"] * 1e6 + _PRICES[model]["out"] * 1e6
    )


@pytest.mark.parametrize("model", MODELS)
def test_context_window_resolves(model):
    from agentic.agent import model_registry

    with patch.object(model_registry, "_openrouter_registry", return_value={}):
        assert model_registry.resolve_context_window(model) == _CONTEXT


def test_registration_never_overrides_an_existing_provider_entry(
    restore_lyceum_registrations,
):
    """A litellm release that ships `lyceum` itself keeps its own entry."""
    from litellm.llms.openai_like.json_loader import (
        JSONProviderRegistry,
        SimpleProviderConfig,
    )

    theirs = SimpleProviderConfig(
        "lyceum", {"base_url": "https://theirs.example/v1", "api_key_env": "X"}
    )
    JSONProviderRegistry._providers["lyceum"] = theirs
    importlib.reload(setup)

    assert JSONProviderRegistry._providers["lyceum"] is theirs


def test_an_existing_model_entry_keeps_all_but_the_measured_keys(
    restore_lyceum_registrations,
):
    """litellm's live cost map already describes these models, from Lyceum's
    model list. Such an entry stays, prices included; only what was measured
    against the API (the context window it enforces, the reasoning_effort
    levels it accepts, image input) is written over it, so those hold
    whichever entry the process started with."""
    theirs = {
        "litellm_provider": "lyceum",
        "mode": "chat",
        "max_input_tokens": 1_048_576,
        "max_output_tokens": 65_536,
        "input_cost_per_token": 9e-06,
        "output_cost_per_token": 9e-05,
        "supports_reasoning": True,
        "source": "theirs",
    }
    litellm.model_cost[KIMI] = dict(theirs)
    if hasattr(litellm.get_model_info, "cache_clear"):
        litellm.get_model_info.cache_clear()
    importlib.reload(setup)

    entry = litellm.model_cost[KIMI]
    assert entry["input_cost_per_token"] == 9e-06
    assert entry["output_cost_per_token"] == 9e-05
    assert entry["source"] == "theirs"
    assert entry["max_input_tokens"] == _CONTEXT
    assert tuple(entry["reasoning_effort_levels"]) == _KIMI_EFFORTS
    assert supported_reasoning_efforts(KIMI) == frozenset(_KIMI_EFFORTS)
    assert normalize_reasoning_effort("xhigh", KIMI) == "max"


@pytest.mark.parametrize(
    ("model", "takes_images"), [(GLM, False), (KIMI, True), (FLASH, True)]
)
def test_image_input_is_as_measured_whatever_an_existing_entry_says(
    restore_lyceum_registrations, model, takes_images
):
    """GLM-5.3 answers an image part with HTTP 400; the other two take
    images. An entry already in litellm's map that says otherwise is
    corrected, so supports_vision can't report GLM-5.3 as taking images."""
    litellm.model_cost[model] = {
        "litellm_provider": "lyceum",
        "mode": "chat",
        "max_input_tokens": 1_048_576,
        "max_output_tokens": 65_536,
        "supports_reasoning": True,
        "supports_vision": not takes_images,
    }
    if hasattr(litellm.get_model_info, "cache_clear"):
        litellm.get_model_info.cache_clear()
    importlib.reload(setup)

    assert litellm.model_cost[model]["supports_vision"] is takes_images
    assert litellm.supports_vision(model=model) is takes_images


def test_registration_is_idempotent(restore_lyceum_registrations):
    from litellm.llms.openai_like.json_loader import JSONProviderRegistry

    before = JSONProviderRegistry._providers["lyceum"]
    entries = {m: copy.deepcopy(litellm.model_cost[m]) for m in LYCEUM_MODEL_IDS}
    importlib.reload(setup)

    assert JSONProviderRegistry._providers["lyceum"] is before
    assert {m: litellm.model_cost[m] for m in LYCEUM_MODEL_IDS} == entries


def test_model_entries_share_no_mutable_state_with_litellm():
    """Mutating what agentic exports can't change litellm's live entries,
    and one model's entry can't change another's."""
    live = [litellm.model_cost[m] for m in MODELS]

    for model, entry in zip(MODELS, live, strict=True):
        assert entry is not setup.LYCEUM_MODELS[model]
    assert len({id(entry) for entry in live}) == len(MODELS)
    for entry in (*live, *setup.LYCEUM_MODELS.values()):
        assert isinstance(entry["reasoning_effort_levels"], tuple)

    setup.LYCEUM_MODELS[GLM]["max_output_tokens"] = 1
    try:
        assert litellm.model_cost[GLM]["max_output_tokens"] == 65_536
    finally:
        setup.LYCEUM_MODELS[GLM]["max_output_tokens"] = 65_536


def test_a_failed_provider_registration_registers_no_models(
    restore_lyceum_registrations,
):
    """Without the provider, lyceum/ ids can't be called, so agentic must
    not add them to litellm's model map (validators would accept them)."""
    for model in LYCEUM_MODEL_IDS:
        litellm.model_cost.pop(model, None)
    from litellm.llms.openai_like.json_loader import JSONProviderRegistry

    JSONProviderRegistry._providers.pop(LYCEUM_PROVIDER, None)
    # Undone when the block exits, even on a failure, so the fixture's
    # reload registers lyceum again.
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, "litellm.llms.openai_like.json_loader", None)
        importlib.reload(setup)

    assert setup.LYCEUM_PROVIDER_REGISTERED is False
    for model in LYCEUM_MODEL_IDS:
        assert model not in litellm.model_cost


def test_a_refused_model_registration_warns_and_leaves_berget_up(
    restore_lyceum_registrations, caplog
):
    """litellm is a floor, not a pin: should its register_model refuse a
    lyceum/ entry, `import agentic` still succeeds and Berget is untouched.
    Lyceum is taken out whole: no provider (the ids would be callable with
    no price), no model entries, LYCEUM_PROVIDER_REGISTERED False."""
    from litellm.llms.openai_like.json_loader import JSONProviderRegistry

    for model in LYCEUM_MODEL_IDS:
        litellm.model_cost.pop(model, None)
    JSONProviderRegistry._providers.pop(LYCEUM_PROVIDER, None)
    real_register_model = litellm.register_model

    def register_model(model_cost, **kwargs):
        lyceum = [m for m in model_cost if m.startswith("lyceum/")]
        if lyceum:
            # Fails part-way, after litellm took the first entry.
            real_register_model({lyceum[0]: model_cost[lyceum[0]]}, **kwargs)
            raise RuntimeError("refused")
        return real_register_model(model_cost, **kwargs)

    with (
        pytest.MonkeyPatch.context() as mp,
        caplog.at_level(logging.WARNING, logger="agentic.llm.setup"),
    ):
        mp.setattr(litellm, "register_model", register_model)
        importlib.reload(setup)

    assert setup.LYCEUM_PROVIDER_REGISTERED is False
    assert LYCEUM_PROVIDER not in JSONProviderRegistry._providers
    for model in LYCEUM_MODEL_IDS:
        assert model not in litellm.model_cost
    assert "lyceum_models_not_registered" in caplog.text
    assert setup.BERGET_PROVIDER_REGISTERED is True
    assert litellm.get_llm_provider("berget/zai-org/GLM-5.3-Flash")[1] == "berget"
    assert litellm.supports_reasoning(model="berget/zai-org/GLM-5.3-Flash") is True


def test_a_missing_registry_warns_instead_of_failing(monkeypatch, caplog):
    """A litellm that moved the openai_like registry must not break
    `import agentic`; only lyceum/ ids stop resolving."""
    monkeypatch.setitem(sys.modules, "litellm.llms.openai_like.json_loader", None)

    with caplog.at_level(logging.WARNING, logger="agentic.llm.setup"):
        registered = setup._register_lyceum_provider()

    assert registered is False
    assert "lyceum_provider_not_registered" in caplog.text
    assert "lyceum/ models will not resolve" in caplog.text


def test_fresh_import_registers_lyceum_on_the_bundled_map():
    """In a fresh interpreter on litellm's bundled cost map (no live
    download), `import agentic` alone makes the Lyceum ids usable, and prints
    nothing."""
    code = (
        "import os; os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] = 'True'; "
        "import litellm; import agentic; "
        f"models = {MODELS!r}; "
        "assert all(litellm.get_llm_provider(m)[1] == 'lyceum' for m in models); "
        "assert all(litellm.supports_reasoning(model=m) for m in models); "
        "assert all(litellm.get_model_info(m)['max_input_tokens'] == 1000000 "
        "for m in models); "
        f"assert litellm.supports_vision(model={GLM!r}) is False"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout == ""


def test_a_cost_map_refresh_keeps_the_full_entries():
    """litellm replays each registration after a cost-map refresh. On a
    bundled-map start agentic registers the full entries; a refresh to a map
    without the Lyceum ids (litellm's background retry after a failed
    import-time download) must restore them whole, not as stubs of the
    measured keys."""
    code = (
        "import os; os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] = 'True'; "
        "import litellm; import agentic; "
        "from litellm.litellm_core_utils.get_model_cost_map import "
        "adopt_model_cost_map; "
        "from agentic.llm.setup import LYCEUM_MODELS; "
        "new = {k: v for k, v in litellm.model_cost.items() "
        "if not k.startswith('lyceum/')}; "
        "adopt_model_cost_map(new); "
        "litellm.get_model_info.cache_clear() "
        "if hasattr(litellm.get_model_info, 'cache_clear') else None; "
        "import json; print(json.dumps({m: {k: litellm.model_cost[m].get(k) "
        "for k in e} for m, e in LYCEUM_MODELS.items()}))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )

    assert result.returncode == 0, result.stderr
    after = json.loads(result.stdout)
    for model, entry in setup.LYCEUM_MODELS.items():
        expected = json.loads(json.dumps(entry))  # tuples as lists
        assert after[model] == expected, model


def test_a_cost_map_refresh_keeps_litellm_entries_and_the_measured_keys():
    """A start on a map that already has litellm's own Lyceum entries keeps
    their prices, with the measured keys written over them; a refresh to
    such a map again keeps litellm's prices and the measured keys."""
    theirs = {
        "litellm_provider": "lyceum",
        "mode": "chat",
        "max_input_tokens": 1_048_576,
        "max_output_tokens": 65_536,
        "input_cost_per_token": 9e-06,
        "output_cost_per_token": 9e-05,
        "supports_reasoning": True,
        "supports_vision": True,
    }
    code = (
        "import os; os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] = 'True'; "
        "import json; import litellm; "
        f"theirs = json.loads({json.dumps(json.dumps(theirs))}); "
        f"models = {MODELS!r}; "
        "litellm.model_cost.update({m: dict(theirs) for m in models}); "
        "import agentic; "
        "from litellm.litellm_core_utils.get_model_cost_map import "
        "adopt_model_cost_map; "
        "new = dict(litellm.model_cost); "
        "new.update({m: dict(theirs) for m in models}); "
        "adopt_model_cost_map(new); "
        "print(json.dumps({m: litellm.model_cost[m] for m in models}, default=list))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )

    assert result.returncode == 0, result.stderr
    after = json.loads(result.stdout)
    for model in MODELS:
        assert after[model]["input_cost_per_token"] == 9e-06
        assert after[model]["output_cost_per_token"] == 9e-05
        assert after[model]["max_input_tokens"] == _CONTEXT
        assert after[model]["reasoning_effort_levels"] == list(_EFFORTS[model])
        assert after[model]["supports_vision"] is (model != GLM)


def test_a_refresh_that_drops_the_ids_after_a_live_map_start_keeps_full_entries():
    """The normal start: litellm's live map already has the Lyceum ids, so
    their entries are litellm's. A later refresh adopts a map without them
    (litellm's bundled map). The replayed registration must restore complete
    entries, litellm's prices included, not stubs of the measured keys
    (costed at 0, no max_output_tokens, no reasoning)."""
    theirs = {
        "litellm_provider": "lyceum",
        "mode": "chat",
        "max_input_tokens": 1_048_576,
        "max_output_tokens": 65_536,
        "max_tokens": 65_536,
        "input_cost_per_token": 9e-06,
        "output_cost_per_token": 9e-05,
        "supports_reasoning": True,
        "supports_function_calling": True,
        "supports_vision": True,
    }
    code = (
        "import os; os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] = 'True'; "
        "import json; import litellm; "
        "from litellm.litellm_core_utils.get_model_cost_map import "
        "adopt_model_cost_map; "
        f"theirs = json.loads({json.dumps(json.dumps(theirs))}); "
        f"models = {MODELS!r}; "
        "bundled = dict(litellm.model_cost); "
        "live = dict(bundled); live.update({m: dict(theirs) for m in models}); "
        "adopt_model_cost_map(live); "
        "import agentic; "
        "adopt_model_cost_map({k: v for k, v in bundled.items() "
        "if not k.startswith('lyceum/')}); "
        "litellm.get_model_info.cache_clear() "
        "if hasattr(litellm.get_model_info, 'cache_clear') else None; "
        "from litellm.router_utils.reasoning_effort_capability import "
        "resolve_supported_reasoning_efforts; "
        "print(json.dumps({m: {**litellm.model_cost[m], "
        "'supports_reasoning_info': litellm.supports_reasoning(model=m)} "
        "for m in models}, default=list))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )

    assert result.returncode == 0, result.stderr
    after = json.loads(result.stdout)
    for model in MODELS:
        entry = after[model]
        assert entry["input_cost_per_token"] == 9e-06, model
        assert entry["output_cost_per_token"] == 9e-05, model
        assert entry["max_output_tokens"] == 65_536, model
        assert entry["supports_reasoning"] is True, model
        assert entry["supports_reasoning_info"] is True, model
        assert entry["max_input_tokens"] == _CONTEXT, model
        assert entry["reasoning_effort_levels"] == list(_EFFORTS[model]), model
        assert entry["supports_vision"] is (model != GLM), model
        # What LYCEUM_MODELS has and litellm's entry lacks is there too.
        assert (
            entry["cache_read_input_token_cost"]
            == (setup.LYCEUM_MODELS[model]["cache_read_input_token_cost"])
        ), model


def test_a_registration_that_fails_part_way_is_not_replayed():
    """litellm records every payload for replay before it applies any. Should
    it fail part-way, a later cost-map refresh must not bring the Lyceum ids
    back into the map while the provider is gone."""
    code = textwrap.dedent(
        """
        import os
        os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
        import litellm
        from litellm.litellm_core_utils.get_model_cost_map import (
            adopt_model_cost_map,
        )

        real = litellm.register_model

        def fails_part_way(model_cost, **kwargs):
            lyceum = [m for m in model_cost if m.startswith("lyceum/")]
            if not lyceum:
                return real(model_cost, **kwargs)
            litellm.utils._runtime_registered_model_cost.update(
                {m: dict(v) for m, v in model_cost.items()}
            )
            real({lyceum[0]: model_cost[lyceum[0]]}, **kwargs)
            raise RuntimeError("refused")

        litellm.register_model = fails_part_way
        import agentic
        from agentic.llm import setup

        assert setup.LYCEUM_PROVIDER_REGISTERED is False
        assert setup.BERGET_PROVIDER_REGISTERED is True
        adopt_model_cost_map(dict(litellm.model_cost))
        print(sorted(m for m in litellm.model_cost if m.startswith("lyceum/")))
        print(
            sorted(
                m
                for m in litellm.utils._runtime_registered_model_cost
                if m.startswith("lyceum/")
            )
        )
        print("berget/zai-org/GLM-5.3-Flash" in litellm.model_cost)
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )

    assert result.returncode == 0, result.stderr
    in_map, replayed, berget = result.stdout.splitlines()[-3:]
    assert in_map == "[]"
    assert replayed == "[]"
    assert berget == "True"


# ===== How agentic treats a Lyceum model =====


@pytest.mark.parametrize("model", MODELS)
def test_no_anthropic_cache_breakpoints(model):
    assert uses_explicit_cache_breakpoints(model) is False


@pytest.mark.parametrize("model", MODELS)
def test_reasoning_source_is_lyceum(model):
    """A fallback from Lyceum to another provider drops replayed reasoning."""
    assert _reasoning_source(model) == "lyceum"


@pytest.mark.parametrize("model", MODELS)
def test_reasoning_effort_ladder_is_what_the_model_accepts(model):
    assert supported_reasoning_efforts(model) == frozenset(_EFFORTS[model])


@pytest.mark.parametrize(
    ("model", "effort"),
    [(model, effort) for model in MODELS for effort in _EFFORTS[model]],
)
def test_an_accepted_reasoning_effort_is_sent_as_requested_and_allow_listed(
    model, effort
):
    """Every level a model accepts goes out unchanged; litellm drops
    reasoning_effort for a provider it has no param list for, so it is sent
    with an allow-list."""
    assert reasoning_call_kwargs(effort, model) == {
        "reasoning_effort": effort,
        "allowed_openai_params": ["reasoning_effort"],
    }


@pytest.mark.parametrize(("requested", "sent"), [("minimal", "low"), ("xhigh", "max")])
def test_kimi_gets_the_nearest_level_for_one_it_rejects(requested, sent):
    """Kimi K3.1 Pro on Lyceum answers `minimal` and `xhigh` with HTTP 400,
    so the nearest level it takes is sent instead."""
    assert normalize_reasoning_effort(requested, KIMI) == sent
    assert reasoning_call_kwargs(requested, KIMI) == {
        "reasoning_effort": sent,
        "allowed_openai_params": ["reasoning_effort"],
    }


def test_an_unregistered_lyceum_model_gets_no_forced_effort():
    """A lyceum/ id litellm's map doesn't describe may not reason: no
    allow-list, so drop_params drops the effort instead of sending it."""
    model = "lyceum/foo/bar"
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


@pytest.fixture
def other_lyceum_model():
    """A lyceum/ id agentic doesn't register, described the way litellm's
    live cost map describes its Lyceum models: reasoning, no levels."""
    model = "lyceum/moonshotai/kimi-k2.7-code"
    litellm.model_cost[model] = {
        "litellm_provider": "lyceum",
        "mode": "chat",
        "max_input_tokens": 262_144,
        "max_output_tokens": 65_536,
        "supports_reasoning": True,
        "supports_function_calling": True,
    }
    if hasattr(litellm.get_model_info, "cache_clear"):
        litellm.get_model_info.cache_clear()
    yield model
    litellm.model_cost.pop(model, None)
    if hasattr(litellm.get_model_info, "cache_clear"):
        litellm.get_model_info.cache_clear()


@pytest.mark.parametrize("requested", _ALL_EFFORTS)
def test_another_lyceum_model_without_declared_levels_gets_no_effort(
    other_lyceum_model, requested
):
    """Nothing says which levels such a model takes, and litellm checks no
    effort for an openai_like provider: none is sent, which Lyceum accepts."""
    model = other_lyceum_model

    assert normalize_reasoning_effort(requested, model) is None
    assert reasoning_call_kwargs(requested, model) == {}
    sent, (p1, p2) = _intercept(model)
    with p1, p2:
        output = _agent(model, requested).run("hi")

    assert output.content == "hello"
    assert "reasoning_effort" not in json.loads(sent[0].content)


def test_another_lyceum_model_with_declared_levels_gets_them(other_lyceum_model):
    """An entry that does declare its levels is followed."""
    model = other_lyceum_model
    litellm.model_cost[model]["reasoning_effort_levels"] = ["low", "high"]
    if hasattr(litellm.get_model_info, "cache_clear"):
        litellm.get_model_info.cache_clear()

    assert reasoning_call_kwargs("xhigh", model) == {
        "reasoning_effort": "high",
        "allowed_openai_params": ["reasoning_effort"],
    }


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("temperature", [0.0, 0.3])
def test_temperature_is_kept(model, temperature):
    assert sampling_call_kwargs(model, temperature, "high") == {
        "temperature": temperature
    }


# ===== What goes over the wire =====


def _chat_completion(model: str) -> dict:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": model.removeprefix("lyceum/"),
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


def _intercept(model: str, *, refuse_while=None):
    """Patches answering every POST with a chat completion; records them.
    While ``refuse_while()`` is true, the answer is Lyceum's context-overflow
    error instead."""
    sent: list[httpx.Request] = []

    def send(self, request, *args, **kwargs):
        if request.method == "POST":
            sent.append(request)
            if refuse_while is not None and refuse_while():
                return httpx.Response(400, json=_OVERFLOW_BODY, request=request)
        return httpx.Response(200, json=_chat_completion(model), request=request)

    async def asend(self, request, *args, **kwargs):
        return send(self, request)

    return sent, (
        patch.object(httpx.Client, "send", send),
        patch.object(httpx.AsyncClient, "send", asend),
    )


@pytest.mark.parametrize("model", MODELS)
def test_completion_goes_to_lyceum_with_the_bearer_key(model):
    sent, (p1, p2) = _intercept(model)
    with p1, p2:
        response = litellm.completion(
            model=model,
            messages=[{"role": "user", "content": "hi"}],
            **reasoning_call_kwargs("high", model),
        )

    request = sent[0]
    body = json.loads(request.content)
    assert str(request.url) == f"{API_BASE}/chat/completions"
    assert request.headers["authorization"] == "Bearer lk-lyceum-test"
    assert body["model"] == model.removeprefix("lyceum/")
    assert body["reasoning_effort"] == "high"
    assert response.choices[0].message.content == "hello"
    assert response.choices[0].message.reasoning_content == "thinking"
    assert litellm.completion_cost(response) == pytest.approx(
        10 * _PRICES[model]["in"] + 5 * _PRICES[model]["out"]
    )


def test_completion_honours_lyceum_api_base(monkeypatch):
    monkeypatch.setenv("LYCEUM_API_BASE", "https://lyceum.example/v1")
    sent, (p1, p2) = _intercept(GLM)
    with p1, p2:
        litellm.completion(model=GLM, messages=[{"role": "user", "content": "hi"}])

    assert str(sent[0].url) == "https://lyceum.example/v1/chat/completions"


def test_an_explicit_api_key_wins_over_the_env():
    """BYOK: the key the caller passes is the one sent."""
    sent, (p1, p2) = _intercept(GLM)
    with p1, p2:
        litellm.completion(
            model=GLM, messages=[{"role": "user", "content": "hi"}], api_key="lk-byok"
        )

    assert sent[0].headers["authorization"] == "Bearer lk-byok"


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
    assert str(request.url) == f"{API_BASE}/chat/completions"
    assert request.headers["authorization"] == "Bearer lk-lyceum-test"
    assert body["model"] == model.removeprefix("lyceum/")
    assert body.get("reasoning_effort") == effort
    assert body["temperature"] == 0.3
    if tools is not None:
        assert [t["function"]["name"] for t in body["tools"]] == tools
    assert "cache_control" not in request.content.decode()


def _agent(model: str, reasoning_effort: str = "high") -> Agent:
    return Agent(
        model=model,
        system_prompt="test",
        temperature=0.3,
        reasoning_effort=reasoning_effort,
    )


@pytest.mark.parametrize("model", MODELS)
def test_agent_run(model):
    sent, (p1, p2) = _intercept(model)
    with p1, p2:
        output = _agent(model).run("hi", tools={"echo": _echo_tool()})

    assert output.content == "hello"
    _assert_agent_request(sent[0], model, tools=["echo"])


@pytest.mark.parametrize(
    ("model", "requested", "sent_effort"),
    [
        (KIMI, "minimal", "low"),
        (KIMI, "xhigh", "max"),
        (GLM, "minimal", "minimal"),
        (FLASH, "xhigh", "xhigh"),
    ],
)
def test_agent_run_sends_an_effort_the_model_accepts(model, requested, sent_effort):
    sent, (p1, p2) = _intercept(model)
    with p1, p2:
        output = _agent(model, requested).run("hi")

    assert output.content == "hello"
    _assert_agent_request(sent[0], model, effort=sent_effort)


def _sse_body(model: str) -> bytes:
    """A chat.completion.chunk stream as Lyceum sends it: reasoning_content
    deltas, then content deltas, then a usage chunk, then [DONE]."""
    bare = model.removeprefix("lyceum/")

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


# ===== A prompt over the context window =====


def test_a_context_overflow_is_classified_as_prompt_too_long():
    """Lyceum's overflow error has no error.code and the same type as every
    other bad request; the loop has to know it by its message."""
    sent, (p1, p2) = _intercept(FLASH, refuse_while=lambda: True)
    with p1, p2, pytest.raises(litellm.BadRequestError) as raised:
        litellm.completion(
            model=FLASH, messages=[{"role": "user", "content": "hi"}], num_retries=0
        )

    assert len(sent) == 1
    assert classify_error(raised.value) == "prompt_too_long"
    assert not is_request_too_large(raised.value)


def test_another_bad_request_is_not_a_context_overflow():
    """Lyceum's other 400s share the overflow's error type. This one is
    Kimi's answer to a reasoning_effort it rejects, verbatim."""
    error = litellm.BadRequestError(
        message=(
            "LyceumException - Error code: 400 - {'error': {'message': "
            '\'unsupported reasoning_effort="xhigh"; supported values are '
            "`low`, `medium`, `high`, and `max`', 'type': 'bad_request_error', "
            "'param': None}}"
        ),
        model=KIMI,
        llm_provider="lyceum",
    )

    assert classify_error(error) == "unrecoverable"


def test_agent_run_answers_a_context_overflow_with_reactive_compaction():
    """Lyceum refuses the request until the loop reacts to the overflow (the
    same request sent again is refused again), then answers."""
    events: list[dict] = []

    def not_compacted_yet() -> bool:
        return not any(e.get("type") == "reactive_compact" for e in events)

    sent, (p1, p2) = _intercept(FLASH, refuse_while=not_compacted_yet)
    with p1, p2:
        output = _agent(FLASH).run(
            "hi", context=ExecutionContext(on_event=events.append)
        )

    assert output.status == ExecutionStatus.COMPLETED, output.error
    assert output.content == "hello"
    assert [e for e in events if e.get("type") == "reactive_compact"]


# ===== Running Kimi on Lyceum: last step, parallel tool calls, request size =====


def _tool_call_completion(model: str, calls: int = 1) -> dict:
    body = _chat_completion(model)
    body["choices"][0]["finish_reason"] = "tool_calls"
    body["choices"][0]["message"] = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": f"call_{i}",
                "type": "function",
                "function": {"name": "echo", "arguments": f'{{"n": {i}}}'},
            }
            for i in range(calls)
        ],
    }
    return body


def _scripted(answers: list[dict]):
    """Patches answering the n-th POST with ``answers[n]``; records them."""
    sent: list[httpx.Request] = []

    def send(self, request, *args, **kwargs):
        sent.append(request)
        return httpx.Response(200, json=answers[len(sent) - 1], request=request)

    return sent, patch.object(httpx.Client, "send", send)


def _bodies(sent: list[httpx.Request]) -> list[dict]:
    return [json.loads(request.content) for request in sent]


def test_the_last_step_keeps_the_tools_and_sends_tool_choice_none(monkeypatch):
    """Lyceum answered the last step with an EMPTY content when the tools were
    withheld; with the tools kept and tool_choice "none" it answers."""
    monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "false")
    sent, p = _scripted([_tool_call_completion(KIMI), _chat_completion(KIMI)])
    with p:
        output = _agent(KIMI).run("hi", tools={"echo": _echo_tool()}, max_steps=2)

    assert output.status == ExecutionStatus.COMPLETED, output.error
    assert output.content == "hello"
    first, last = _bodies(sent)
    assert "tool_choice" not in first
    assert [t["function"]["name"] for t in last["tools"]] == ["echo"]
    assert last["tool_choice"] == "none"
    # The same tool definitions as the earlier step: the cached prefix holds.
    assert last["tools"] == first["tools"]


@pytest.mark.parametrize("value", [False, True])
def test_parallel_tool_calls_goes_over_the_wire(monkeypatch, value):
    """litellm passes parallel_tool_calls through for an openai_like provider
    as it is (no allow-list needed, unlike reasoning_effort); Lyceum honours
    false."""
    monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "false")
    sent, p = _scripted([_tool_call_completion(KIMI), _chat_completion(KIMI)])
    agent = Agent(model=KIMI, temperature=0.3, parallel_tool_calls=value)
    with p:
        output = agent.run("hi", tools={"echo": _echo_tool()}, max_steps=3)

    assert output.status == ExecutionStatus.COMPLETED, output.error
    first, second = _bodies(sent)
    assert first["parallel_tool_calls"] is value
    assert second["parallel_tool_calls"] is value


def test_parallel_tool_calls_unset_is_not_sent(monkeypatch):
    monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "false")
    sent, p = _scripted([_tool_call_completion(KIMI, calls=3), _chat_completion(KIMI)])
    with p:
        output = _agent(KIMI).run("hi", tools={"echo": _echo_tool()}, max_steps=3)

    assert output.status == ExecutionStatus.COMPLETED, output.error
    assert all("parallel_tool_calls" not in body for body in _bodies(sent))


def test_an_answer_with_tool_call_markup_is_withheld(monkeypatch, caplog):
    monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "false")
    leaked = _chat_completion(KIMI)
    leaked["choices"][0]["message"]["content"] = (
        "<|tool_calls_section_begin|><|tool_call_begin|>functions.echo:0"
        "<|tool_call_argument_begin|>{}<|tool_call_end|>"
    )
    sent, p = _scripted([_tool_call_completion(KIMI), leaked])
    with p, caplog.at_level(logging.WARNING, logger="agentic.agent.agent"):
        output = _agent(KIMI).run("hi", tools={"echo": _echo_tool()}, max_steps=2)

    assert output.status == ExecutionStatus.COMPLETED, output.error
    assert output.content is None
    assert "final_answer_withheld" in caplog.text
    assert "<|" not in caplog.text


def _png_data_url(n_bytes: int) -> str:
    """A data URL of about ``n_bytes``: a PNG header (1240 x 1754, an A4 page
    at 150 DPI) and filler."""
    import base64
    import struct

    header = (
        b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + struct.pack(">II", 1240, 1754)
    )
    prefix = "data:image/png;base64,"
    raw = header + b"\x00" * ((n_bytes - len(prefix)) * 3 // 4 - len(header))
    return prefix + base64.b64encode(raw).decode()


def _image_heavy_input(images: int, image_bytes: int) -> list[dict]:
    return [
        {"role": "user", "content": "Look at these pages."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Pages:"},
                *[
                    {
                        "type": "image_url",
                        "image_url": {"url": _png_data_url(image_bytes)},
                    }
                    for _ in range(images)
                ],
            ],
        },
        {"role": "assistant", "content": "Seen."},
        {"role": "user", "content": "Now answer."},
    ]


def test_a_lyceum_request_stays_within_15_mb(monkeypatch):
    """Lyceum answered an 18 MB request with HTTP 413 (16 MB passed). The
    image guard holds a Lyceum request at 15 MB, its text included, where
    the default inline image budget (20 MB) would send 16 MB of images."""
    monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "false")
    events: list[dict] = []
    sent, p = _scripted([_chat_completion(FLASH)])
    with p:
        output = _agent(FLASH).run(
            _image_heavy_input(images=4, image_bytes=4_000_000),
            context=ExecutionContext(on_event=events.append),
        )

    assert output.status == ExecutionStatus.COMPLETED, output.error
    assert len(sent[0].content) <= 15_000_000
    body = json.loads(sent[0].content)
    images = [
        block
        for message in body["messages"]
        if isinstance(message["content"], list)
        for block in message["content"]
        if block.get("type") == "image_url"
    ]
    assert len(images) == 3
    assert [e["type"] for e in events].count("inline_images_removed") == 1
    # The history keeps every image; only the request was limited.
    assert (
        sum(
            1
            for message in output.messages
            if isinstance(message.get("content"), list)
            for block in message["content"]
            if block.get("type") == "image_url"
        )
        == 4
    )


def test_after_a_413_the_retry_keeps_the_tighter_budget_within_the_limit(
    monkeypatch,
):
    """A request under Lyceum's 15 MB limit can still be refused with 413
    (here by an upstream whose limit is 8 MB). The retry halves the image
    bytes that were sent, and that tighter budget wins over the room the
    15 MB limit leaves."""
    monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "false")
    events: list[dict] = []
    sent: list[httpx.Request] = []

    def send(self, request, *args, **kwargs):
        if request.method != "POST":  # a model-list lookup
            return httpx.Response(404, json={}, request=request)
        sent.append(request)
        # This upstream's real limit is lower than the one registered.
        if len(request.content) > 8_000_000:
            return httpx.Response(
                413,
                json={"error": {"message": "Request Entity Too Large"}},
                request=request,
            )
        return httpx.Response(200, json=_chat_completion(FLASH), request=request)

    with patch.object(httpx.Client, "send", send):
        output = _agent(FLASH).run(
            _image_heavy_input(images=3, image_bytes=4_000_000),
            context=ExecutionContext(on_event=events.append),
        )

    assert output.status == ExecutionStatus.COMPLETED, output.error

    def images(request):
        return [
            block
            for message in json.loads(request.content)["messages"]
            if isinstance(message["content"], list)
            for block in message["content"]
            if block.get("type") == "image_url"
        ]

    assert len(images(sent[0])) == 3  # 12 MB of images fit in 15 MB
    assert len(images(sent[-1])) == 1  # half of 12 MB: one 4 MB image
    tightened = [e for e in events if e["type"] == "image_limit_tightened"]
    assert len(tightened) == 1
    assert tightened[0]["reason"] == "request_too_large"


_LYCEUM_413_BODY = {
    "error": {
        "message": "request body too large",
        "type": "request_entity_too_large_error",
        "param": None,
    }
}


def test_the_413_lyceum_sends_is_a_size_refusal():
    """Lyceum's answer to a body over 16 MiB (measured 2026-12-08), as
    litellm raises it: a BadRequestError, status_code 413."""
    error = None

    def send(self, request, *args, **kwargs):
        return httpx.Response(413, json=_LYCEUM_413_BODY, request=request)

    with patch.object(httpx.Client, "send", send):
        try:
            litellm.completion(model=KIMI, messages=[{"role": "user", "content": "hi"}])
        except Exception as e:
            error = e

    assert type(error).__name__ == "BadRequestError"
    assert error.status_code == 413
    assert classify_error(error) == "prompt_too_long"
    assert is_request_too_large(error)
    # The text alone tells it too, for a wrapper that drops the status code.
    assert is_request_too_large(Exception(str(error)))


def test_one_tool_result_over_the_limit_is_sent_within_15_mb(monkeypatch):
    """A search whose result alone carries more than Lyceum's 16 MiB of
    images. The newest result's images were never removed, so every request
    for that step was refused with 413 and the run failed; they are removed
    down to the limit now, the search's first pages kept."""
    monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "false")
    events: list[dict] = []
    sent: list[httpx.Request] = []
    answers = [_tool_call_completion(KIMI), _chat_completion(KIMI)]

    def send(self, request, *args, **kwargs):
        if request.method != "POST":  # a model-list lookup
            return httpx.Response(404, json={}, request=request)
        sent.append(request)
        if len(request.content) > 16 * 1024 * 1024:
            return httpx.Response(413, json=_LYCEUM_413_BODY, request=request)
        return httpx.Response(200, json=answers.pop(0), request=request)

    pages = BuiltinTool(
        name="echo",
        description="search",
        input_schema={"type": "object", "properties": {}},
        handler=lambda args, ctx: [
            {"type": "text", "text": "Results:"},
            *[
                {"type": "image_url", "image_url": {"url": _png_data_url(1_000_000)}}
                for _ in range(20)
            ],
        ],
    )
    with patch.object(httpx.Client, "send", send):
        output = _agent(KIMI).run(
            "Research this.",
            tools={"echo": pages},
            context=ExecutionContext(on_event=events.append),
        )

    assert output.status == ExecutionStatus.COMPLETED, output.error
    assert len(sent) == 2
    assert all(len(request.content) <= 15_000_000 for request in sent)
    removed = [e for e in events if e["type"] == "inline_images_removed"]
    assert [(e["images_before"], e["images_after"]) for e in removed] == [(20, 14)]


def test_another_provider_keeps_the_default_inline_image_budget(monkeypatch):
    """Berget has no request limit in PROVIDER_MAX_REQUEST_BYTES: the same
    16 MB of images go out whole, as before."""
    monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "false")
    monkeypatch.setenv("BERGET_API_KEY", "bk-test")
    berget = "berget/zai-org/GLM-5.3-Flash"
    sent, p = _scripted([_chat_completion(berget)])
    with p:
        output = Agent(model=berget).run(
            _image_heavy_input(images=4, image_bytes=4_000_000)
        )

    assert output.status == ExecutionStatus.COMPLETED, output.error
    assert len(sent[0].content) > 16_000_000
