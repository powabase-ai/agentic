"""
LiteLLM Reranker - unified interface for multiple reranking providers.

Supports all providers via litellm.rerank():
- Cohere: rerank-english-v3.0, rerank-multilingual-v3.0
- Jina AI: jina-reranker-v2-base-multilingual
- Voyage: rerank-2.5, rerank-2.5-lite
- Together AI: Salesforce/Llama-Rank-V1
- Azure AI: various models
- VLLM (self-hosted): any model via hosted_vllm/ prefix
"""

import asyncio
import logging
from typing import Any

from agentic.knowledge.model_config import RERANKER_DEFAULT_MODEL
from agentic.knowledge.reranker.base import Reranker, RerankResult
from agentic.llm.provider_keys import scoped_key_for_model
from agentic.outbound import check_model_identifier, pinned_httpx_client

logger = logging.getLogger(__name__)

# Providers whose litellm rerank path sends through the ``client`` it is
# given (``base_llm_http_handler.rerank`` with ``client=``), checked against
# litellm's rerank_api/main.py for the pinned versions (>=1.103.2,<1.109).
# A custom api_base is sent through a pinned client (see
# agentic.outbound.pinned_httpx_client), so it reaches only the address that
# was checked. Every other provider is refused a custom api_base: together_ai
# calls its own handler without the client, and bedrock, watsonx and
# vertex_ai sign requests with ambient cloud credentials.
PINNABLE_RERANK_PROVIDERS = frozenset(
    {
        "azure_ai",
        "cohere",
        "dashscope",
        "deepinfra",
        "fireworks_ai",
        "hosted_vllm",
        "huggingface",
        "infinity",
        "jina_ai",
        "litellm_proxy",
        "nvidia_nim",
        "voyage",
    }
)


def _rerank_provider(kwargs: dict[str, Any]) -> str | None:
    """The provider litellm.rerank resolves this call to, or None."""
    import litellm

    try:
        _model, provider, _key, _base = litellm.get_llm_provider(
            model=kwargs["model"],
            custom_llm_provider=kwargs.get("custom_llm_provider"),
            api_base=kwargs.get("api_base"),
            api_key=kwargs.get("api_key"),
        )
    except Exception:  # noqa: BLE001 - an unknown provider cannot be pinned
        return None
    return str(provider) if provider else None


def _pinned_litellm_client(api_base: str, timeout: Any) -> Any:
    """A litellm ``HTTPHandler`` whose httpx client sends only to
    ``api_base``'s checked address: no redirects, no proxy, one DNS lookup
    (here) for every attempt litellm makes. TLS and default headers follow
    litellm's own client."""
    from litellm.llms.custom_httpx.http_handler import (
        HTTPHandler,
        get_default_headers,
        get_ssl_configuration,
    )

    client = pinned_httpx_client(
        api_base,
        timeout=timeout,
        verify=get_ssl_configuration(None),
        headers=get_default_headers(),
        log_label="reranker api_base",
    )
    return HTTPHandler(timeout=timeout, client=client)


class LiteLLMReranker(Reranker):
    """
    Universal reranker using LiteLLM for multi-provider support.

    Args:
        model: Model identifier (e.g., 'cohere/rerank-english-v3.0'). A name
            containing '://' is refused (UnsafeModelIdentifierError).
        api_key: Optional API key (defaults to environment variable)
        api_base: Optional custom API endpoint (for self-hosted VLLM, etc.).
            Checked like any user-configured URL and sent through a client
            pinned to the checked address (no redirects, no proxy). Only the
            providers in PINNABLE_RERANK_PROVIDERS take one; for any other
            provider rerank() raises ValueError.
        timeout: Request timeout in seconds (default: 120)
        **provider_params: Provider-specific parameters

    Example:
        >>> reranker = LiteLLMReranker(model="cohere/rerank-english-v3.0")
        >>> results = reranker.rerank("What is AI?", ["doc1", "doc2"])
    """

    def __init__(
        self,
        model: str = RERANKER_DEFAULT_MODEL,
        api_key: str | None = None,
        api_base: str | None = None,
        timeout: int = 120,
        **provider_params: Any,
    ):
        check_model_identifier(model)
        self.model = model
        self.api_key = api_key
        self.api_base = api_base
        self.timeout = timeout
        self.provider_params = provider_params

        logger.info(f"Initialized LiteLLM reranker with model: {model}")

    def _apply_scope_key(self, kwargs: dict[str, Any]) -> None:
        """Set the call's key from the open
        :func:`agentic.llm.provider_keys.provider_keys_scope`, if it covers
        the model's provider. Applied last, so it wins over ``api_key`` and
        any ``api_key`` in ``provider_params``. A call with an ``api_base``
        (own or in ``provider_params``) keeps its own key: the scope's key is
        for the provider's own endpoint and is never sent elsewhere."""
        if kwargs.get("api_base"):
            return
        scoped = scoped_key_for_model(self.model)
        if scoped is not None:
            kwargs["api_key"] = scoped

    def rerank(
        self,
        query: str,
        documents: list[str],
        top_n: int | None = None,
    ) -> list[RerankResult]:
        """Re-score documents against a query using litellm.rerank()."""
        try:
            from litellm import rerank as litellm_rerank
        except ImportError:
            raise ImportError(
                "litellm is required for LiteLLMReranker. "
                "Install with: pip install litellm"
            ) from None

        if not documents:
            return []

        kwargs: dict[str, Any] = {
            "model": self.model,
            "query": query,
            "documents": documents,
            "timeout": self.timeout,
        }

        if top_n is not None:
            kwargs["top_n"] = top_n
        if self.api_key:
            kwargs["api_key"] = self.api_key
        if self.api_base:
            kwargs["api_base"] = self.api_base

        kwargs["num_retries"] = 3
        kwargs.update(self.provider_params)
        self._apply_scope_key(kwargs)
        check_model_identifier(kwargs["model"])

        handler = None
        if kwargs.get("api_base"):
            # A custom endpoint: send through a client pinned to it, or not at
            # all. Never litellm's own client, which follows redirects, uses
            # HTTP(S)_PROXY and resolves the host again on every attempt.
            provider = _rerank_provider(kwargs)
            if provider not in PINNABLE_RERANK_PROVIDERS:
                raise ValueError(
                    f"A custom api_base is not supported for reranker provider "
                    f"{provider!r}; use one of {sorted(PINNABLE_RERANK_PROVIDERS)}"
                )
            handler = _pinned_litellm_client(kwargs["api_base"], self.timeout)
            kwargs["client"] = handler

        try:
            response = litellm_rerank(**kwargs)

            results = [
                RerankResult(
                    index=item["index"],
                    relevance_score=item["relevance_score"],
                    text=documents[item["index"]],
                )
                for item in response.results
            ]

            # Sort by relevance_score descending
            results.sort(key=lambda r: r.relevance_score, reverse=True)

            logger.debug(
                f"Reranked {len(documents)} documents using {self.model}, "
                f"returning {len(results)} results"
            )

            return results

        except Exception as e:
            logger.error(f"Reranking failed with {self.model}: {e}")
            raise
        finally:
            if handler is not None:
                handler.client.close()

    async def arerank(
        self,
        query: str,
        documents: list[str],
        top_n: int | None = None,
    ) -> list[RerankResult]:
        """Async version of rerank, run in a worker thread.

        ``asyncio.to_thread`` copies the caller's context, so litellm
        callbacks see its contextvars.
        """
        return await asyncio.to_thread(self.rerank, query, documents, top_n)


class CohereReranker(LiteLLMReranker):
    """Cohere reranker (convenience alias).

    Example:
        >>> reranker = CohereReranker()  # Uses rerank-english-v3.0
    """

    def __init__(self, model: str = RERANKER_DEFAULT_MODEL, **kwargs: Any):
        super().__init__(model=model, **kwargs)


class VoyageReranker(LiteLLMReranker):
    """Voyage AI reranker (convenience alias).

    Example:
        >>> reranker = VoyageReranker()  # Uses rerank-2.5
    """

    def __init__(self, model: str = "voyage/rerank-2.5", **kwargs: Any):
        super().__init__(model=model, **kwargs)


class JinaReranker(LiteLLMReranker):
    """Jina AI reranker (convenience alias).

    Example:
        >>> reranker = JinaReranker()  # Uses jina-reranker-v2-base-multilingual
    """

    def __init__(
        self,
        model: str = "jina_ai/jina-reranker-v2-base-multilingual",
        **kwargs: Any,
    ):
        super().__init__(model=model, **kwargs)
