"""A model name that is a URL never reaches litellm (litellm would call it:
``huggingface/http://...``, ``oobabooga/http://...``)."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from agentic.knowledge.embedder.litellm import LiteLLMEmbedder
from agentic.knowledge.reranker.litellm import LiteLLMReranker
from agentic.llm.routing import api_key_kwargs
from agentic.outbound import UnsafeModelIdentifierError

URL_MODELS = [
    "huggingface/http://10.0.0.1/embed",
    "oobabooga/http://internal.svc:8080/v1",
    "openai/HTTPS://x.test/",
]


@pytest.mark.parametrize("model", URL_MODELS)
def test_embedder_refuses_a_url_model(model):
    with pytest.raises(UnsafeModelIdentifierError):
        LiteLLMEmbedder(model=model)


def test_embedder_checks_again_before_the_call():
    embedder = LiteLLMEmbedder(model="text-embedding-3-small")
    embedder.model = URL_MODELS[0]
    with patch("litellm.embedding") as call:
        with pytest.raises(UnsafeModelIdentifierError):
            embedder.embed_batch(["x"])
    call.assert_not_called()


def test_embedder_checks_a_model_in_provider_params():
    embedder = LiteLLMEmbedder(model="text-embedding-3-small")
    embedder.provider_params = {"model": URL_MODELS[1]}
    with patch("litellm.embedding") as call:
        with pytest.raises(UnsafeModelIdentifierError):
            embedder.embed_batch(["x"])
    call.assert_not_called()


@pytest.mark.parametrize("model", URL_MODELS)
def test_reranker_refuses_a_url_model(model):
    with pytest.raises(UnsafeModelIdentifierError):
        LiteLLMReranker(model=model)


def test_reranker_checks_again_before_the_call():
    reranker = LiteLLMReranker(model="cohere/rerank-v3.5")
    reranker.model = URL_MODELS[0]
    with patch("litellm.rerank") as call:
        with pytest.raises(UnsafeModelIdentifierError):
            reranker.rerank("q", ["d"])
    call.assert_not_called()


@pytest.mark.parametrize("model", URL_MODELS)
def test_completion_kwargs_refuse_a_url_model(model):
    # Every completion call agentic makes spreads api_key_kwargs(model, ...).
    with pytest.raises(UnsafeModelIdentifierError):
        api_key_kwargs(model, "k")


def test_agent_never_calls_litellm_with_a_url_model():
    from agentic.agent.agent import Agent

    agent = Agent(system_prompt="s", model=URL_MODELS[0])
    with (
        patch("agentic.agent.agent.litellm.completion") as completion,
        patch("agentic.agent.agent.litellm.acompletion") as acompletion,
    ):
        try:
            agent.run("hi")
        except Exception:  # noqa: BLE001 - how the run fails is not the point
            pass
    completion.assert_not_called()
    acompletion.assert_not_called()


@pytest.mark.parametrize(
    "model", ["text-embedding-3-small", "cohere/embed-english-v3.0", "a:b/c"]
)
def test_ordinary_names_pass(model):
    LiteLLMEmbedder(model=model)
    api_key_kwargs(model, "k")
