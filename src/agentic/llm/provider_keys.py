"""Provider keys a caller supplies for the model calls of one run.

A host that lets its caller bring an AI provider key for one run (rather than
using the keys it has configured) opens :func:`provider_keys_scope` around the
run. Inside the scope, every litellm call agentic makes to a model of a
covered provider is sent with the caller's key: the ReAct loop and its
fallback model, compaction, delegated and merging agents, tree search, the
LiteLLM embedder and reranker. An ``api_key`` passed to an ``Agent``, embedder
or reranker does not override it, so a covered provider is never called with
another key in the scope, and nothing falls back to the host's key for it.
Providers the scope does not name keep their usual key.

Two exceptions, both deliberate: an embedder or reranker with its own
``api_base`` keeps its own key (the caller's key is for the provider's own
endpoint and is never sent to another address), and a host's direct litellm
calls must ask :func:`scoped_key_for_model` themselves.

The scope is a ``ContextVar``, so it follows the run into asyncio tasks and
into threads started with ``contextvars.copy_context().run`` (as agentic's own
worker threads are). A thread started without the context does not see it.

Keys stay in memory. :class:`ProviderKeys` never shows a key in its ``repr``
and refuses to be pickled, so it cannot reach a task queue or a cache by
accident. While a scope is open its keys are also registered for
:func:`redact`, which the loop applies to error texts and tool results, and
which :func:`install_log_redaction` applies to every log record.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar

import litellm

__all__ = [
    "REDACTED",
    "ProviderKeys",
    "current_provider_keys",
    "install_log_redaction",
    "provider_keys_scope",
    "provider_of_model",
    "redact",
    "scoped_key_for_model",
]

REDACTED = "[REDACTED]"

# litellm names Google's providers "gemini" (AI Studio) and "vertex_ai"; a key
# filed under "google" covers both, so no Google call in a scope that names
# google is made with another key (a Vertex call with an AI Studio key fails
# rather than fall back).
_PROVIDER_ALIASES = {"gemini": "google", "vertex_ai": "google"}


class ProviderKeys:
    """An immutable map of provider name to API key.

    Provider names are litellm's (``openai``, ``anthropic``, ``openrouter``,
    ...), lower case; ``google`` also covers litellm's ``gemini`` and
    ``vertex_ai``. Its
    ``repr`` names the providers only, and it cannot be pickled or copied
    into another object graph by ``copy.deepcopy``: it stays the same object.
    """

    __slots__ = ("_keys",)

    def __init__(self, keys: Mapping[str, str]) -> None:
        cleaned: dict[str, str] = {}
        for provider, key in keys.items():
            if not isinstance(provider, str) or not provider.strip():
                raise ValueError("a provider name must be a non-empty string")
            if not isinstance(key, str) or not key.strip():
                raise ValueError(
                    f"the key for {provider.strip().lower()} must be a non-empty string"
                )
            cleaned[provider.strip().lower()] = key
        object.__setattr__(self, "_keys", cleaned)

    def __setattr__(self, name, value):
        raise AttributeError("ProviderKeys is immutable")

    @property
    def providers(self) -> frozenset[str]:
        """The provider names this map has a key for."""
        return frozenset(self._keys)

    def key_for_provider(self, provider: str | None) -> str | None:
        """The key for litellm provider ``provider``, or None."""
        if not provider:
            return None
        key = self._keys.get(provider)
        if key is None and provider in _PROVIDER_ALIASES:
            key = self._keys.get(_PROVIDER_ALIASES[provider])
        return key

    def covers(self, provider: str | None) -> bool:
        return self.key_for_provider(provider) is not None

    def _values(self) -> tuple[str, ...]:
        return tuple(self._keys.values())

    def __bool__(self) -> bool:
        return bool(self._keys)

    def __len__(self) -> int:
        return len(self._keys)

    def __repr__(self) -> str:
        return f"ProviderKeys(providers={sorted(self._keys)!r})"

    __str__ = __repr__

    def __reduce__(self):
        raise TypeError("ProviderKeys cannot be pickled: provider keys stay in memory")

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


_current: ContextVar[ProviderKeys | None] = ContextVar(
    "agentic_provider_keys", default=None
)

# Keys of every scope open in this process, counted, for redact(). A
# process-wide registry rather than the ContextVar: a log record or an error
# text can be produced on a thread that does not carry the run's context.
_active_lock = threading.Lock()
_active: dict[str, int] = {}
# Longest first, so a key that contains another is replaced whole.
_active_sorted: tuple[str, ...] = ()


def _register(keys: ProviderKeys) -> None:
    global _active_sorted
    with _active_lock:
        for key in keys._values():
            _active[key] = _active.get(key, 0) + 1
        _active_sorted = tuple(sorted(_active, key=len, reverse=True))


def _unregister(keys: ProviderKeys) -> None:
    global _active_sorted
    with _active_lock:
        for key in keys._values():
            count = _active.get(key, 0) - 1
            if count > 0:
                _active[key] = count
            else:
                _active.pop(key, None)
        _active_sorted = tuple(sorted(_active, key=len, reverse=True))


@contextmanager
def provider_keys_scope(
    keys: ProviderKeys | Mapping[str, str] | None,
) -> Iterator[ProviderKeys | None]:
    """Use ``keys`` for the model calls made inside this block.

    ``None`` or an empty map opens no scope (an enclosing one stays in
    force). Scopes do not merge: an inner scope replaces the outer one for its
    duration. Yields the :class:`ProviderKeys` in force.
    """
    if keys is None or (not isinstance(keys, ProviderKeys) and not keys):
        yield _current.get()
        return
    scoped = keys if isinstance(keys, ProviderKeys) else ProviderKeys(keys)
    if not scoped:
        yield _current.get()
        return
    _register(scoped)
    token = _current.set(scoped)
    try:
        yield scoped
    finally:
        try:
            _current.reset(token)
        except ValueError:
            # Closed from another context (a generator that opened the scope,
            # finalized elsewhere): that context never had it set.
            pass
        _unregister(scoped)


def current_provider_keys() -> ProviderKeys | None:
    """The :class:`ProviderKeys` of the innermost open scope, or None."""
    return _current.get()


def provider_of_model(model: str) -> str | None:
    """The litellm provider ``model`` routes to, or None when litellm cannot
    tell. A Responses-bridge name (``openai/responses/<model>``) counts as its
    provider's."""
    try:
        return litellm.get_llm_provider(model.replace("/responses/", "/", 1))[1]
    except Exception:
        return None


def scoped_key_for_model(model: str | None) -> str | None:
    """The caller's key for ``model``'s provider in the open scope, or None
    when no scope is open or it does not cover that provider."""
    keys = _current.get()
    if keys is None or not model:
        return None
    return keys.key_for_provider(provider_of_model(model))


def redact(text):
    """``text`` with every key of an open scope replaced by ``[REDACTED]``.

    Anything that is not a ``str`` is returned unchanged. With no scope open
    this returns at once.
    """
    keys = _active_sorted
    if not keys or not isinstance(text, str):
        return text
    for key in keys:
        if key in text:
            text = text.replace(key, REDACTED)
    return text


_log_redaction_lock = threading.Lock()
_log_redaction_installed = False


def install_log_redaction() -> None:
    """Redact the keys of open scopes from every log record from now on.

    Wraps the logging record factory, so it holds for every logger and
    handler, litellm's included. A record is changed only while a scope is
    open and only when its text holds a key: its message is formatted,
    redacted and stored without args, and its traceback is formatted and
    redacted into ``exc_text`` (which formatters print instead of formatting
    ``exc_info`` again). Idempotent.
    """
    global _log_redaction_installed
    with _log_redaction_lock:
        if _log_redaction_installed:
            return
        previous = logging.getLogRecordFactory()
        formatter = logging.Formatter()

        def factory(*args, **kwargs):
            record = previous(*args, **kwargs)
            if not _active_sorted:
                return record
            try:
                message = record.getMessage()
            except Exception:
                return record
            cleaned = redact(message)
            if cleaned != message:
                record.msg = cleaned
                record.args = None
            if record.exc_info and record.exc_info[1] is not None:
                exc_text = formatter.formatException(record.exc_info)
                cleaned_exc = redact(exc_text)
                if cleaned_exc != exc_text:
                    record.exc_text = cleaned_exc
            return record

        logging.setLogRecordFactory(factory)
        _log_redaction_installed = True
