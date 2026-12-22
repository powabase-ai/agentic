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

Provider names are litellm's (``litellm.provider_list``, plus the providers
agentic registers, such as ``berget`` and ``lyceum``) and ``google``, which
covers litellm's ``gemini`` (Google AI Studio). A key for ``openai`` also
covers ``text-completion-openai`` and one for ``mistral`` covers
``codestral``. Vertex AI does not authenticate with an API key (litellm uses
the host's Google Cloud credentials), so in a scope that names ``google`` or
``gemini`` a ``vertex_ai`` / ``vertex_ai_beta`` model is refused with
:class:`ProviderKeyScopeError` before anything is sent; a bare ``gemini-*``
name resolves to Vertex and is refused too (name it ``gemini/...``).

Exceptions, both deliberate: an embedder or reranker with its own
``api_base`` keeps its own key (the caller's key is for the provider's own
endpoint and is never sent to another address), and a host's direct litellm
calls must ask :func:`scoped_key_for_model` themselves.

The scope is a ``ContextVar``, so it follows the run into asyncio tasks and
into threads started with ``contextvars.copy_context().run`` (as agentic's own
worker threads are). ``Agent.stream()`` / ``astream()`` capture the scope open
when they are called and re-enter it while they are iterated, so a stream
consumed after the block has closed still runs on the caller's keys. Such a
stream runs in a copy of the context taken when ``stream()`` / ``astream()``
was called: context variables the caller sets later are not seen by it, and
what it sets is not visible to the caller. A copied
context that outlives its scope does not keep the keys: once the scope is
closed, a call to a provider it covered raises :class:`ProviderKeyScopeError`
there instead of falling back to another key. A host whose thread outlives the
request opens the scope again in that thread.

Keys stay in memory. :class:`ProviderKeys` never shows a key in its ``repr``
and refuses to be pickled, so it cannot reach a task queue or a cache by
accident. :func:`redact` replaces the current scope's keys (the loop applies it
to error texts and tool results). :func:`install_log_redaction` replaces the
keys of every scope open in the process in log records: message, args,
traceback, stack info and string attributes such as ``extra`` fields.
"""

from __future__ import annotations

import asyncio
import contextvars
import functools
import logging
import re
import threading
from collections.abc import AsyncIterator, Generator, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from types import MappingProxyType
from typing import Any

import litellm

from agentic.llm.setup import OPENAI_LIKE_PROVIDERS

__all__ = [
    "MAX_KEY_LENGTH",
    "MIN_KEY_LENGTH",
    "REDACTED",
    "ProviderKeyScopeError",
    "ProviderKeys",
    "aiterate_within",
    "current_provider_keys",
    "is_caller_key_rejection",
    "install_log_redaction",
    "iterate_within",
    "provider_keys_scope",
    "provider_of_model",
    "redact",
    "refuses_uncovered_fallback",
    "scope_iterator",
    "scoped_key_for_model",
    "uninstall_log_redaction",
]

logger = logging.getLogger(__name__)

REDACTED = "[REDACTED]"

# No provider issues keys this short. A short "key" would also make the
# redaction replace common text in logs, so it is refused.
MIN_KEY_LENGTH = 20
MAX_KEY_LENGTH = 1024
_KEY_SHAPE = re.compile(r"[!-~]+")  # printable ASCII, no whitespace

# litellm provider -> other names a key for it may be filed under.
_PROVIDER_ALIASES: dict[str, tuple[str, ...]] = {
    "gemini": ("google",),
    "text-completion-openai": ("openai",),
    "codestral": ("mistral",),
}
# Providers that do not authenticate with an API key, refused in a scope that
# names the key on the left (they would run on the host's credentials).
_REFUSED_UNDER: dict[str, frozenset[str]] = {
    "google": frozenset({"vertex_ai", "vertex_ai_beta"}),
    "gemini": frozenset({"vertex_ai", "vertex_ai_beta"}),
}


def _names_for(provider: str | None) -> frozenset[str]:
    """The names a key for litellm provider ``provider`` may be filed under:
    the provider itself and its aliases (``gemini`` -> ``google``, ...)."""
    if not provider:
        return frozenset()
    return frozenset((provider, *_PROVIDER_ALIASES.get(provider, ())))


@functools.cache
def _known_providers() -> frozenset[str]:
    names = {str(getattr(p, "value", p)) for p in litellm.provider_list}
    return frozenset(names | set(OPENAI_LIKE_PROVIDERS) | {"google"})


class ProviderKeyScopeError(ValueError):
    """A model call inside a provider-keys scope that cannot be made on the
    caller's key: a provider that takes no API key (Vertex AI under a
    ``google`` key), or a provider of a scope that has closed. Raised before
    anything is sent. The message names the model and provider, never a key."""

    def __init__(self, model: str, provider: str, reason: str) -> None:
        self.model = model
        self.provider = provider
        self.reason = reason
        super().__init__(f"not calling {model} ({provider}): {reason}")


class ProviderKeys:
    """An immutable map of provider name to API key.

    Provider names must be known to litellm (or be ``google``); they are
    lower-cased, and two names that differ only in case are refused. A key is
    printable ASCII without whitespace, :data:`MIN_KEY_LENGTH` to
    :data:`MAX_KEY_LENGTH` characters, holding letters and digits. Errors
    never quote a key. Its ``repr`` names the providers only; it cannot be
    pickled, and ``copy`` / ``deepcopy`` return the same object.
    """

    __slots__ = ("_keys",)

    def __init__(self, keys: Mapping[str, str]) -> None:
        known = _known_providers()
        cleaned: dict[str, str] = {}
        for provider, key in keys.items():
            if not isinstance(provider, str) or not provider.strip():
                raise ValueError("a provider name must be a non-empty string")
            name = provider.strip().lower()
            if name not in known:
                raise ValueError("a provider name is not one litellm knows")
            if name in cleaned:
                raise ValueError(f"the provider {name} is named twice")
            if not isinstance(key, str):
                raise ValueError(f"the key for {name} must be a string")
            if not MIN_KEY_LENGTH <= len(key) <= MAX_KEY_LENGTH:
                raise ValueError(
                    f"the key for {name} must be {MIN_KEY_LENGTH} to "
                    f"{MAX_KEY_LENGTH} characters long"
                )
            if (
                not _KEY_SHAPE.fullmatch(key)
                or not any(c.isalpha() for c in key)
                or not any(c.isdigit() for c in key)
            ):
                raise ValueError(
                    f"the key for {name} must be printable ASCII without "
                    "whitespace, with letters and digits"
                )
            cleaned[name] = key
        object.__setattr__(self, "_keys", MappingProxyType(cleaned))

    def __setattr__(self, name, value):
        raise AttributeError("ProviderKeys is immutable")

    def __delattr__(self, name):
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
        if key is None:
            for alias in _PROVIDER_ALIASES.get(provider, ()):
                key = self._keys.get(alias)
                if key is not None:
                    break
        return key

    def refuses(self, provider: str | None) -> bool:
        """Whether a call to litellm provider ``provider`` is refused in a
        scope of these keys (Vertex AI when ``google`` or ``gemini`` is named)."""
        return bool(provider) and any(
            provider in _REFUSED_UNDER.get(name, ()) for name in self._keys
        )

    def covers(self, provider: str | None) -> bool:
        return self.key_for_provider(provider) is not None or self.refuses(provider)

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


class _Scope:
    """One open (or closed) ``provider_keys_scope`` block: the value of the
    ContextVar. Closing it drops the keys, so a context that still holds it
    (a copy that outlived the block, or one whose reset failed) has no keys,
    and refuses calls to the providers it covered."""

    __slots__ = (
        "keys",
        "providers",
        "parent",
        "refuse_uncovered_fallback",
        "_snapshot",
    )

    def __init__(
        self, keys: ProviderKeys, parent: _Scope | None, refuse_uncovered_fallback: bool
    ):
        self.keys: ProviderKeys | None = keys
        self.providers = keys.providers
        self.parent = parent
        self.refuse_uncovered_fallback = refuse_uncovered_fallback
        self._snapshot = keys._values()

    @property
    def open(self) -> bool:
        return self.keys is not None

    def close(self) -> None:
        self.keys = None


_current: ContextVar[_Scope | None] = ContextVar("agentic_provider_keys", default=None)

# Keys of every scope open in this process, counted, for log redaction only:
# a log record can be produced on a thread that does not carry the run's
# context. Results, events and stored text use the current scope's keys.
_active_lock = threading.Lock()
_active: dict[str, int] = {}
# Longest first, so a key that contains another is replaced whole.
_active_sorted: tuple[str, ...] = ()


def _register(snapshot: tuple[str, ...]) -> None:
    global _active_sorted
    with _active_lock:
        for key in snapshot:
            _active[key] = _active.get(key, 0) + 1
        _active_sorted = tuple(sorted(_active, key=len, reverse=True))


def _unregister(snapshot: tuple[str, ...]) -> None:
    global _active_sorted
    with _active_lock:
        for key in snapshot:
            count = _active.get(key, 0) - 1
            if count > 0:
                _active[key] = count
            else:
                _active.pop(key, None)
        _active_sorted = tuple(sorted(_active, key=len, reverse=True))


@contextmanager
def provider_keys_scope(
    keys: ProviderKeys | Mapping[str, str] | None,
    *,
    refuse_uncovered_fallback: bool = False,
) -> Iterator[ProviderKeys | None]:
    """Use ``keys`` for the model calls made inside this block.

    ``None`` or an empty map opens no scope (an enclosing one stays in
    force). Scopes do not merge: an inner scope replaces the outer one for its
    duration. With ``refuse_uncovered_fallback`` an agent whose model the
    scope covers does not move to a ``fallback_model`` of a provider the scope
    does not cover (that call would be paid with another key). Yields the
    :class:`ProviderKeys` in force.
    """
    if keys is None or (not isinstance(keys, ProviderKeys) and not keys):
        yield current_provider_keys()
        return
    scoped = keys if isinstance(keys, ProviderKeys) else ProviderKeys(keys)
    if not scoped:
        yield current_provider_keys()
        return
    cell = _Scope(scoped, _current.get(), refuse_uncovered_fallback)
    _register(cell._snapshot)
    token = _current.set(cell)
    try:
        yield scoped
    finally:
        cell.close()
        try:
            _current.reset(token)
        except ValueError:
            # Closed from another context (a generator that opened the scope,
            # finalized elsewhere). The opening context still holds the cell,
            # but closed: it has no keys and refuses their providers.
            logger.warning(
                "provider_keys_scope_closed_from_another_context",
                extra={"providers": sorted(cell.providers)},
            )
        _unregister(cell._snapshot)


def current_provider_keys() -> ProviderKeys | None:
    """The :class:`ProviderKeys` of the innermost open scope, or None."""
    cell = _current.get()
    while cell is not None and not cell.open:
        cell = cell.parent
    return cell.keys if cell is not None else None


def refuses_uncovered_fallback() -> bool:
    """Whether the innermost open scope was opened with
    ``refuse_uncovered_fallback``."""
    cell = _current.get()
    while cell is not None and not cell.open:
        cell = cell.parent
    return bool(cell and cell.refuse_uncovered_fallback)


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
    when no scope is open or it does not cover that provider.

    Raises :class:`ProviderKeyScopeError` when the call must not be made at
    all: the provider takes no API key and the scope names the key that would
    otherwise cover it (Vertex AI under ``google``), or the scope that covered
    the provider has closed in this context.
    """
    cell = _current.get()
    if cell is None or not model:
        return None
    provider = provider_of_model(model)
    while cell is not None:
        if not cell.open:
            if _names_for(provider) & cell.providers or any(
                provider in _REFUSED_UNDER.get(name, ()) for name in cell.providers
            ):
                raise ProviderKeyScopeError(
                    model, provider or "?", "its provider keys scope has closed"
                )
            cell = cell.parent
            continue
        keys = cell.keys
        if keys.refuses(provider):
            raise ProviderKeyScopeError(
                model,
                provider or "?",
                "this provider authenticates without an API key, so the run's "
                "google key cannot be used; name the model gemini/<model>",
            )
        return keys.key_for_provider(provider)
    return None


def is_caller_key_rejection(error: BaseException | None) -> bool:
    """Whether ``error`` is a key rejection of a call the open scope covers:
    the provider refused the scope's key (litellm's 401/403 errors, which name
    their provider and model), there was no usable key
    (``MissingProviderKeyError``) for a covered provider, or the scope refused
    the call (:class:`ProviderKeyScopeError`, also in a context whose scope has
    closed). A rejection of another provider's key, or an error that names no
    provider (a custom tool's 403, say), is not one: it keeps its usual
    handling."""
    if error is None:
        return False
    if isinstance(error, ProviderKeyScopeError):
        return True
    from agentic.agent.errors import is_key_rejection

    if not is_key_rejection(error):
        return False
    keys = current_provider_keys()
    if keys is None:
        return False
    candidates = [
        getattr(error, "llm_provider", None),
        getattr(error, "provider", None),
    ]
    model = getattr(error, "model", None)
    if isinstance(model, str) and model:
        candidates.append(provider_of_model(model))
    return any(
        isinstance(p, str) and p and keys.key_for_provider(p) is not None
        for p in candidates
    )


# ----------------------------------------------------------------------------
# Iterating a stream inside a scope


def iterate_within(
    inner: Generator[Any, Any, Any], manager: AbstractContextManager[Any]
) -> Generator[Any, Any, Any]:
    """``inner``, run step by step inside ``manager``, in a context of its own.

    The context is a copy of the one current now; ``manager`` is entered in it
    at the first step and left when ``inner`` ends or is closed, and every step
    of ``inner`` runs in it. So the scope is in force for the whole iteration,
    wherever and whenever it happens, and the context of the thread iterating
    is never written. ``send`` / ``throw`` / ``close`` and the return value
    pass through.
    """
    return _iterate_within(inner, manager, contextvars.copy_context())


def _iterate_within(inner, manager, ctx):
    ctx.run(manager.__enter__)
    try:
        action, arg = inner.send, None
        while True:
            try:
                item = ctx.run(action, arg)
            except StopIteration as stop:
                return stop.value
            try:
                arg = yield item
                action = inner.send
            except GeneratorExit:
                raise
            except BaseException as exc:
                action, arg = inner.throw, exc
    finally:
        try:
            ctx.run(inner.close)
        finally:
            ctx.run(manager.__exit__, None, None, None)


async def _aiterate_within(inner, manager, ctx):
    async def step():
        return await inner.__anext__()

    async def aclose():
        await inner.aclose()

    ctx.run(manager.__enter__)
    try:
        while True:
            try:
                item = await asyncio.create_task(step(), context=ctx)
            except StopAsyncIteration:
                return
            yield item
    finally:
        try:
            await asyncio.create_task(aclose(), context=ctx)
        finally:
            ctx.run(manager.__exit__, None, None, None)


def aiterate_within(inner: AsyncIterator[Any], manager: AbstractContextManager[Any]):
    """The async generator counterpart of :func:`iterate_within`: every step
    of ``inner`` runs as a task in a context of its own, inside ``manager``."""
    return _aiterate_within(inner, manager, contextvars.copy_context())


def scope_iterator(inner):
    """``inner`` (a generator or async generator), bound to the provider-keys
    scope open now: it is iterated inside that scope even after the block has
    closed. Without an open scope ``inner`` is returned as is."""
    cell = _current.get()
    while cell is not None and not cell.open:
        cell = cell.parent
    if cell is None:
        return inner
    manager = provider_keys_scope(
        cell.keys, refuse_uncovered_fallback=cell.refuse_uncovered_fallback
    )
    if hasattr(inner, "__anext__"):
        return aiterate_within(inner, manager)
    return iterate_within(inner, manager)


# ----------------------------------------------------------------------------
# Redaction


def _replace(text: str, keys) -> str:
    for key in keys:
        if key in text:
            text = text.replace(key, REDACTED)
    return text


def _deep(value, keys):
    """``value`` with ``keys`` replaced in every string it holds (str, and
    the str / list / tuple / dict values inside lists, tuples and dicts; an
    exception whose text holds a key becomes that text, redacted). The same
    object when nothing changed."""
    if isinstance(value, str):
        return _replace(value, keys)
    if isinstance(value, (list, tuple)):
        items = [_deep(v, keys) for v in value]
        if all(a is b for a, b in zip(items, value, strict=True)):
            return value
        if isinstance(value, list):
            return items
        if hasattr(type(value), "_fields"):
            return type(value)(*items)  # a named tuple
        return tuple(items)
    if isinstance(value, dict):
        out = {}
        changed = False
        for k, v in value.items():
            nk = _replace(k, keys) if isinstance(k, str) else k
            nv = _deep(v, keys)
            changed = changed or nk is not k or nv is not v
            out[nk] = nv
        return out if changed else value
    if isinstance(value, BaseException):
        text = str(value)
        cleaned = _replace(text, keys)
        return cleaned if cleaned is not text else value
    return value


def redact(value, keys: ProviderKeys | None = None):
    """``value`` with the current scope's keys (or ``keys``) replaced by
    ``[REDACTED]`` in every string it holds (see :func:`_deep`). Other scopes'
    keys are not touched, so a short string some other run calls its key never
    changes this run's text. The same object when nothing changed; returns at
    once with no scope open."""
    keys = keys if keys is not None else current_provider_keys()
    if not keys:
        return value
    return _deep(value, tuple(sorted(keys._values(), key=len, reverse=True)))


_log_redaction_lock = threading.Lock()
_installed: tuple | None = None  # (previous record factory, previous makeRecord)
_in_make_record = threading.local()
_RECORD_FIELDS_HANDLED = frozenset(
    {"msg", "args", "exc_info", "exc_text", "stack_info"}
)


def _scrub_record(record: logging.LogRecord, keys: tuple[str, ...], formatter) -> None:
    try:
        message = record.getMessage()
    except Exception:
        # The logging error report prints msg and args as they are.
        record.msg = _deep(record.msg, keys)
        record.args = _deep(record.args, keys)
    else:
        cleaned = _replace(message, keys) if isinstance(message, str) else message
        if cleaned is not message:
            record.msg = cleaned
            record.args = None
    if record.exc_info and record.exc_info[1] is not None:
        exc_text = formatter.formatException(record.exc_info)
        cleaned_exc = _replace(exc_text, keys)
        if cleaned_exc != exc_text:
            # Handlers that format exc_info again (JSON formatters, error
            # trackers) would see the key: keep only the redacted text.
            record.exc_text = cleaned_exc
            record.exc_info = None
    if isinstance(record.stack_info, str):
        record.stack_info = _replace(record.stack_info, keys)
    for name, value in list(record.__dict__.items()):
        if name in _RECORD_FIELDS_HANDLED:
            continue
        cleaned_value = _deep(value, keys)
        if cleaned_value is not value:
            record.__dict__[name] = cleaned_value


def install_log_redaction() -> None:
    """Redact the keys of every open scope from every log record from now on.

    Hooks record creation (the record factory, and ``Logger.makeRecord``,
    which adds ``extra`` fields after the factory has run), so it holds for
    every logger and handler, litellm's included. Only while a scope is open,
    and only where a key appears: the message (formatted, then stored without
    args), msg and args when formatting fails, the traceback with its chained
    exceptions (a redacted ``exc_text`` replaces ``exc_info``), ``stack_info``
    and the record's other attributes, ``extra`` fields included (strings, and
    strings inside lists, tuples and dicts; an exception whose text holds a key
    becomes its redacted text). Other objects in ``extra`` are not redacted:
    one whose ``str()`` quotes a key is logged as it is. Each record is
    scrubbed once. Output written around logging (``print``, litellm's verbose
    mode) is not covered. Idempotent;
    :func:`uninstall_log_redaction` undoes it.
    """
    global _installed
    with _log_redaction_lock:
        if _installed is not None:
            return
        previous_factory = logging.getLogRecordFactory()
        previous_make = logging.Logger.makeRecord
        formatter = logging.Formatter()

        def factory(*args, **kwargs):
            record = previous_factory(*args, **kwargs)
            keys = _active_sorted
            # Inside makeRecord the record is scrubbed once, there, after
            # its extra fields are set.
            if keys and not getattr(_in_make_record, "active", False):
                _scrub_record(record, keys, formatter)
            return record

        def make_record(self, *args, **kwargs):
            _in_make_record.active = True
            try:
                record = previous_make(self, *args, **kwargs)
            finally:
                _in_make_record.active = False
            keys = _active_sorted
            if keys:
                _scrub_record(record, keys, formatter)
            return record

        factory._agentic_provider_keys = True
        make_record._agentic_provider_keys = True
        logging.setLogRecordFactory(factory)
        logging.Logger.makeRecord = make_record
        _installed = (previous_factory, previous_make)


def uninstall_log_redaction() -> None:
    """Undo :func:`install_log_redaction` (each hook only if it is still the
    one installed)."""
    global _installed
    with _log_redaction_lock:
        if _installed is None:
            return
        previous_factory, previous_make = _installed
        if getattr(logging.getLogRecordFactory(), "_agentic_provider_keys", False):
            logging.setLogRecordFactory(previous_factory)
        if getattr(logging.Logger.makeRecord, "_agentic_provider_keys", False):
            logging.Logger.makeRecord = previous_make
        _installed = None
