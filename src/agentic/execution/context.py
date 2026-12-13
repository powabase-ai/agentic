"""Execution context for agent and orchestration runs."""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any


class MaxDepthExceeded(Exception):
    """Raised when orchestration nesting depth exceeds the limit."""


@dataclass
class TokenBudget:
    """Token budget for a run."""

    max_tokens: int
    used_tokens: int = 0

    @property
    def remaining(self) -> int:
        return max(0, self.max_tokens - self.used_tokens)

    @property
    def exceeded(self) -> bool:
        return self.used_tokens >= self.max_tokens

    def consume(self, tokens: int) -> None:
        self.used_tokens += tokens

    def allocate_child(self) -> TokenBudget:
        """Give a child the remaining budget."""
        return TokenBudget(max_tokens=self.remaining)


class _ChildAbortSignal(threading.Event):
    """A child run's own abort signal: set when it is set itself or when its
    parent's is. Setting it never sets the parent's."""

    # How often wait() looks at the parent's signal.
    _POLL_SECONDS = 0.05

    def __init__(self, parent: threading.Event) -> None:
        super().__init__()
        self._parent = parent

    def is_set(self) -> bool:
        return super().is_set() or self._parent.is_set()

    def wait(self, timeout: float | None = None) -> bool:
        # The parent's Event cannot wake a waiter on this one, so wait in
        # slices and look at the parent between them.
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            if self._parent.is_set():
                return True
            if deadline is None:
                slice_seconds = self._POLL_SECONDS
            else:
                slice_seconds = min(self._POLL_SECONDS, deadline - time.monotonic())
                if slice_seconds <= 0:
                    return self.is_set()
            if super().wait(slice_seconds):
                return True


@dataclass
class ExecutionContext:
    """Runtime context for agent and orchestration executions."""

    execution_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    session_id: str | None = None
    user_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    # Orchestration hierarchy
    parent_run_id: str | None = None
    orchestration_run_id: str | None = None

    # Budget
    budget: TokenBudget | None = None

    # Depth control
    depth: int = 0
    max_depth: int = 3

    # The delegated agent this context runs, when an orchestration started it:
    # its name and the host's id for it (None at the top level).
    agent_name: str | None = None
    agent_id: str | None = None

    # Event persistence callback
    on_event: Callable[[dict[str, Any]], None] | None = None

    # Session history for tools that need conversation context (e.g., KB search)
    session_history: list[dict[str, Any]] | None = None

    # Internal event counter
    _event_seq: int = field(default=0, repr=False)

    # Abort signal (set when client disconnects)
    abort_signal: threading.Event | None = None

    # Approval gate primitives
    _approval_event: threading.Event | None = field(default=None, repr=False)
    _approval_decision: dict | None = field(default=None, repr=False)

    def get_approval_event(self) -> threading.Event:
        """Get or create the approval event for this context."""
        if self._approval_event is None:
            self._approval_event = threading.Event()
        return self._approval_event

    def get_approval_decision(self) -> dict | None:
        """Get the approval decision (set by the /approve endpoint)."""
        return self._approval_decision

    def set_approval_decision(self, decision: dict) -> None:
        """Set the approval decision and unblock the waiting thread."""
        self._approval_decision = decision
        if self._approval_event:
            self._approval_event.set()

    def reset_approval(self) -> None:
        """Clear any prior approval state so the next approval gate starts fresh."""
        self._approval_decision = None
        self._approval_event = threading.Event()

    @property
    def is_aborted(self) -> bool:
        """Check if the execution has been aborted."""
        return self.abort_signal is not None and self.abort_signal.is_set()

    def child_context(
        self,
        *,
        agent_name: str | None = None,
        agent_id: str | None = None,
        own_abort_signal: bool = False,
    ) -> ExecutionContext:
        """Create a context for a sub-agent execution.

        ``agent_name`` and ``agent_id`` name the agent the child runs; every
        event it emits carries them.

        The child shares this context's ``abort_signal`` unless
        ``own_abort_signal`` is true. It then gets a signal of its own that is
        also set when this context's is, so aborting this context still stops
        the child, and aborting the child stops nothing else. A child whose
        run may abort itself needs one: ``Agent.run(timeout_seconds=...)``
        sets its context's signal when the time is up.
        """
        if self.depth >= self.max_depth:
            raise MaxDepthExceeded(f"Max orchestration depth {self.max_depth} reached")
        abort_signal = self.abort_signal
        if own_abort_signal and abort_signal is not None:
            abort_signal = _ChildAbortSignal(abort_signal)
        return ExecutionContext(
            execution_id=str(uuid.uuid4()),
            session_id=self.session_id,
            user_id=self.user_id,
            parent_run_id=self.execution_id,
            orchestration_run_id=self.orchestration_run_id,
            budget=self.budget.allocate_child() if self.budget else None,
            depth=self.depth + 1,
            max_depth=self.max_depth,
            agent_name=agent_name,
            agent_id=agent_id,
            on_event=self.on_event,
            session_history=self.session_history,
            metadata=self.metadata,
            abort_signal=abort_signal,
        )

    def _stamp(self, event: dict[str, Any]) -> None:
        """Name the execution that emitted ``event``: its id and depth, and
        for a delegated agent its name and id. Contexts share one ``on_event``
        down an orchestration, so without this a consumer cannot tell whose
        event it is.

        These four keys always mean the emitter, so no event of this library
        sets one itself: an event about another execution names it with a
        key of its own (``child_execution_id``, ``child_agent_id``). A key
        the event already has is kept, which leaves a host's own events as
        the host wrote them.
        """
        event.setdefault("execution_id", self.execution_id)
        event.setdefault("depth", self.depth)
        if self.agent_name is not None:
            event.setdefault("agent_name", self.agent_name)
        if self.agent_id is not None:
            event.setdefault("agent_id", self.agent_id)

    def emit_event(self, event: dict[str, Any]) -> None:
        """Emit an event via the on_event callback if set."""
        self._event_seq += 1
        event["seq"] = self._event_seq
        event.setdefault("ts", datetime.now(UTC).isoformat())
        self._stamp(event)
        if self.on_event is not None:
            self.on_event(event)

    def emit_delta_event(self, event: dict[str, Any]) -> None:
        """Like emit_event but skips seq/ts injection.

        Used for high-volume delta events (content_delta, reasoning_delta) where
        ordering and timing aren't consumed downstream. Saves a datetime.now()
        per event on streaming runs of reasoning models.
        """
        self._stamp(event)
        if self.on_event is not None:
            self.on_event(event)

    def with_metadata(self, **kwargs: Any) -> ExecutionContext:
        """Create a new context with additional metadata."""
        new_metadata = {**self.metadata, **kwargs}
        return ExecutionContext(
            execution_id=self.execution_id,
            session_id=self.session_id,
            user_id=self.user_id,
            metadata=new_metadata,
            parent_run_id=self.parent_run_id,
            orchestration_run_id=self.orchestration_run_id,
            budget=self.budget,
            depth=self.depth,
            max_depth=self.max_depth,
            agent_name=self.agent_name,
            agent_id=self.agent_id,
            on_event=self.on_event,
            session_history=self.session_history,
            abort_signal=self.abort_signal,
        )
