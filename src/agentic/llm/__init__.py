"""LiteLLM integration: setup, routing, accumulator, extractor."""

from . import setup  # noqa: F401  -- triggers global config on package import

# isort: split
from agentic.llm.answer_markup import clean_final_answer
from agentic.llm.routing import MissingProviderKeyError
from agentic.llm.streaming import (
    AbortedError,
    Message,
    StreamPartialError,
    StreamTruncationError,
    accumulate_stream,
)

__all__ = [
    "AbortedError",
    "Message",
    "MissingProviderKeyError",
    "StreamPartialError",
    "StreamTruncationError",
    "accumulate_stream",
    "clean_final_answer",
]
