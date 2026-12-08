"""Per-provider facts the agent loop reads: which providers take
``tool_choice="none"`` with the tools kept, which take ``parallel_tool_calls``,
and which limit the request body,
and how that limit becomes the inline image budget. Also pins the image token
estimate for the page images the platform sends."""

from __future__ import annotations

import base64
import json
import struct

import pytest

from agentic.agent import compaction
from agentic.agent.compaction import (
    DEFAULT_MAX_INLINE_IMAGE_BYTES,
    _image_tokens,
    inline_image_bytes,
    max_request_bytes,
    request_image_byte_budget,
)
from agentic.llm.routing import accepts_tool_choice_none, supports_parallel_tool_calls
from agentic.llm.setup import PROVIDER_MAX_REQUEST_BYTES

KIMI = "lyceum/moonshotai/kimi-k3.1-pro"


@pytest.mark.parametrize(
    "model",
    [
        "claude-opus-4-8",
        "anthropic/claude-sonnet-5-5",
        "gpt-5.4",
        "openai/gpt-5.4",
        "openai/responses/gpt-5.4",
        "azure/my-deployment",
        "openrouter/moonshotai/kimi-k3",
        "openrouter/anthropic/claude-sonnet-5.5",
        "gemini/gemini-2.5-pro",
        "vertex_ai/gemini-2.5-pro",
        "mistral/mistral-large-latest",
        "berget/zai-org/GLM-5.3-Flash",
        "lyceum/moonshotai/kimi-k3.1-pro",
        "lyceum/z-ai/glm-5.3",
    ],
)
def test_providers_that_take_tool_choice_none(model):
    assert accepts_tool_choice_none(model)


@pytest.mark.parametrize(
    "model",
    [
        "bedrock/anthropic.claude-3-5-sonnet-20240620-v1:0",
        "vertex_ai/claude-sonnet-4-5",
        "ollama/llama3",
        "deepseek/deepseek-chat",
        "not-a-model-anyone-knows",
    ],
)
def test_providers_that_keep_withholding_the_tools(model):
    assert not accepts_tool_choice_none(model)


def test_only_lyceum_has_a_request_limit():
    assert dict(PROVIDER_MAX_REQUEST_BYTES) == {"lyceum": 15_000_000}
    assert max_request_bytes(KIMI) == 15_000_000
    for model in ("gpt-5.4", "claude-opus-4-8", "berget/zai-org/GLM-5.3-Flash"):
        assert max_request_bytes(model) is None
    assert max_request_bytes("not-a-model-anyone-knows") is None


def _image(n: int) -> dict:
    return {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64," + "A" * n},
    }


def test_no_request_limit_leaves_the_configured_budget():
    messages = [{"role": "user", "content": [_image(1000)]}]
    assert request_image_byte_budget("gpt-5.4", messages) is None


def test_the_rest_of_the_request_comes_off_the_limit():
    text = "x" * 2_000_000
    tools = [{"type": "function", "function": {"name": "t", "parameters": {}}}]
    messages = [
        {"role": "system", "content": text},
        {"role": "user", "content": [_image(5_000_000), _image(5_000_000)]},
    ]
    rest = len(
        json.dumps({"messages": messages, "tools": tools}, ensure_ascii=False).encode()
    ) - inline_image_bytes(messages)
    assert request_image_byte_budget(KIMI, messages, tools) == 15_000_000 - rest
    assert 12_900_000 < 15_000_000 - rest < 13_000_000


def test_text_counts_in_utf8_bytes():
    messages = [{"role": "user", "content": "ü" * 1_000_000}]
    assert request_image_byte_budget(KIMI, messages) < 15_000_000 - 1_999_000


def test_text_alone_over_the_limit_leaves_one_byte_not_no_limit():
    """0 would mean "no budget" to the guard."""
    messages = [{"role": "user", "content": "x" * 16_000_000}]
    assert request_image_byte_budget(KIMI, messages) == 1


def test_a_lower_configured_budget_still_wins(monkeypatch):
    monkeypatch.setenv("AGENT_MAX_INLINE_IMAGE_BYTES", "5000000")
    assert (
        request_image_byte_budget(KIMI, [{"role": "user", "content": "hi"}])
        == 5_000_000
    )


def test_the_limit_holds_with_the_configured_guard_off(monkeypatch):
    monkeypatch.setenv("AGENT_MAX_INLINE_IMAGE_BYTES", "0")
    budget = request_image_byte_budget(KIMI, [{"role": "user", "content": "hi"}])
    assert 14_999_000 < budget <= 15_000_000


@pytest.mark.parametrize(
    ("setting", "expected"),
    [
        ("bedrock=19000000", {"lyceum": 15_000_000, "bedrock": 19_000_000}),
        (" lyceum = 12000000 ", {"lyceum": 12_000_000}),
        ("lyceum=0", {}),
        (
            "bedrock=19000000,nonsense,x=y,=5",
            {"lyceum": 15_000_000, "bedrock": 19_000_000},
        ),
        ("", {"lyceum": 15_000_000}),
    ],
)
def test_the_request_limits_can_be_set_per_process(monkeypatch, setting, expected):
    monkeypatch.setenv("AGENT_PROVIDER_MAX_REQUEST_BYTES", setting)
    assert compaction.provider_max_request_bytes() == expected
    assert max_request_bytes(KIMI) == expected.get("lyceum")
    # The defaults themselves are never changed.
    assert dict(PROVIDER_MAX_REQUEST_BYTES) == {"lyceum": 15_000_000}


def test_a_bad_entry_is_logged_once(monkeypatch, caplog):
    """The setting is read on every request; a typo is reported once."""
    monkeypatch.setattr(compaction, "_bad_limit_entries_logged", set())
    monkeypatch.setenv("AGENT_PROVIDER_MAX_REQUEST_BYTES", "bedrock=19MB")
    with caplog.at_level("WARNING", logger="agentic.agent.compaction"):
        for _ in range(3):
            assert compaction.provider_max_request_bytes() == {"lyceum": 15_000_000}
    warnings = [r for r in caplog.records if "AGENT_PROVIDER_MAX" in r.getMessage()]
    assert len(warnings) == 1
    assert "bedrock=19MB" in warnings[0].getMessage()


def test_a_limit_set_for_another_provider_is_enforced(monkeypatch):
    """With a limit set, a provider gets the same up-front guard as Lyceum."""
    from agentic.agent.agent import _within_image_budget

    monkeypatch.setenv("AGENT_PROVIDER_MAX_REQUEST_BYTES", "openai=3000000")
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "looking"},
        {"role": "user", "content": [_image(1_000_000) for _ in range(5)]},
    ]
    limited = _within_image_budget(messages, messages[0], model="gpt-5.4")
    assert inline_image_bytes(limited) <= 3_000_000
    assert _within_image_budget(messages, None) is messages  # no model, no limit


def test_the_configured_budget_stays_soft_on_a_limited_provider(monkeypatch):
    """``AGENT_MAX_INLINE_IMAGE_BYTES`` below the provider's limit trims older
    images but leaves the newest turn's, as on any provider; only the
    provider's own limit removes those."""
    from agentic.agent.agent import _within_image_budget

    monkeypatch.setenv("AGENT_MAX_INLINE_IMAGE_BYTES", "2000000")
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "looking"},
        {"role": "user", "content": [_image(1_000_000) for _ in range(5)]},
    ]
    assert _within_image_budget(messages, messages[0], model=KIMI) is messages

    over = [
        *messages[:2],
        {"role": "user", "content": [_image(1_000_000) for _ in range(16)]},
    ]
    limited = _within_image_budget(over, over[0], model=KIMI)
    assert 14_000_000 <= inline_image_bytes(limited) <= 15_000_000


def test_other_providers_keep_the_default():
    assert DEFAULT_MAX_INLINE_IMAGE_BYTES == 20_000_000
    assert compaction.max_inline_image_bytes() == 20_000_000


def _png_page(width: int, height: int) -> dict:
    header = (
        b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + struct.pack(">II", width, height)
    )
    url = "data:image/png;base64," + base64.b64encode(header + b"\x00" * 8).decode()
    return {"type": "image_url", "image_url": {"url": url}}


def test_an_a4_page_at_150_dpi_estimates_close_above_what_kimi_k3_1_pro_bills():
    """The platform renders PDF pages at 150 DPI (PDFExtractor), so an A4 page
    is 1240 x 1754 px. The dimension estimate gives 2,900 tokens; Kimi K3.1
    Pro billed 2,845 for that page (GLM-5.3: 2,837). 1.9 % above: the
    estimate already errs on the safe side by little, so it stays the same
    for every model."""
    assert _image_tokens(_png_page(1240, 1754)) == 2900
    assert 2845 <= _image_tokens(_png_page(1240, 1754)) <= 2845 * 1.02


@pytest.mark.parametrize(
    "model",
    [
        "gpt-4o",
        "openai/gpt-4o",
        "gpt-5-mini",
        "openai/responses/gpt-5-mini",
        "azure/my-deployment",
        "azure/gpt-4o",
        "azure/gpt-5",
        "openrouter/openai/gpt-4o",
        "mistral/mistral-large-latest",
        "berget/zai-org/GLM-5.3-Flash",
        "lyceum/moonshotai/kimi-k3.1-pro",
        "lyceum/z-ai/glm-5.3-flash",
        "groq/llama-3.3-70b-versatile",
        "deepseek/deepseek-chat",
        "xai/grok-4",
        "anthropic/claude-3-5-sonnet-20241022",
        "claude-opus-4-8",
        # Listed by litellm, which then drops it: no effect there.
        "gemini/gemini-2.5-pro",
        "vertex_ai/gemini-2.5-pro",
        "bedrock/anthropic.claude-3-5-sonnet-20240620-v1:0",
    ],
)
def test_models_that_take_parallel_tool_calls(model):
    assert supports_parallel_tool_calls(model)


@pytest.mark.parametrize(
    "model",
    [
        # litellm raises UnsupportedParamsError for these, 0 requests sent.
        "o3",
        "o3-mini",
        "o4-mini",
        "o3-pro",
        "openai/responses/o3",
        # litellm lists it for every Azure model; the o-series does not take
        # it on OpenAI.
        "azure/o1",
        "azure/o3",
        "azure/o3-mini",
        "azure/o4-mini",
        "azure/o3-pro",
        "azure/responses/o3",
        "ollama_chat/llama3",
        "ollama/llama3",
        "cohere_chat/command-r",
        "not-a-model-anyone-knows",
    ],
)
def test_models_that_do_not_take_parallel_tool_calls(model):
    assert not supports_parallel_tool_calls(model)


@pytest.mark.parametrize("model", [123, True, 1.5, None, "", b"gpt-4o"])
def test_a_model_that_is_not_a_string_does_not_take_parallel_tool_calls(model):
    assert supports_parallel_tool_calls(model) is False
