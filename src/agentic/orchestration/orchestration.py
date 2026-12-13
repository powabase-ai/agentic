"""Orchestration - multi-agent coordination patterns."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from agentic.agent.tools import validate_run_options

if TYPE_CHECKING:
    from agentic.agent.agent import Agent
    from agentic.agent.tools import ToolDefinition
    from agentic.execution.context import ExecutionContext
    from agentic.orchestration.output import OrchestrationOutput
    from agentic.orchestration.session import OrchestrationSession


@dataclass
class OrchestrationEntity:
    """An entity (agent or tool) participating in an orchestration."""

    entity_type: str  # "agent" or "tool"
    agent: Agent | None = None
    tool: ToolDefinition | None = None
    role_description: str | None = None
    config: dict[str, Any] = field(default_factory=dict)
    position: int | None = None
    agent_tools: dict[str, ToolDefinition] | None = None
    # Opaque host identifier for the registered agent. The core library
    # has no opinion on what this is — the host passes its own agent-record
    # ID so delegated runs can be persisted with the right agent_id.
    # None for callers that don't have one.
    agent_id: str | None = None
    # Keyword arguments for the agent's run() (see DelegateTool.run_options).
    # Checked here, where they are set, because only the supervisor strategy
    # builds a DelegateTool. The entity keeps a copy.
    run_options: dict[str, Any] | None = None

    def __post_init__(self):
        if self.run_options is not None:
            self.run_options = dict(self.run_options)
            validate_run_options(self.run_options, self.agent)


class Orchestration:
    """
    Multi-agent coordination.

    Orchestration coordinates multiple agents using a strategy engine:
    - Supervisor: A coordinator agent delegates tasks to specialists

    Example:
        >>> from agentic import Agent, Orchestration
        >>>
        >>> researcher = Agent(name="researcher", ...)
        >>> writer = Agent(name="writer", ...)
        >>>
        >>> orch = Orchestration(
        ...     name="research_write",
        ...     description="Research then write",
        ...     strategy="supervisor",
        ... )
        >>> orch.add_entity(entity_type="agent", agent=researcher, role_description="...")
        >>> orch.add_entity(entity_type="agent", agent=writer, role_description="...")
        >>> output = orch.run("Write an article about AI")
    """

    def __init__(
        self,
        name: str,
        description: str,
        strategy: str = "supervisor",
        orchestrator_config: dict[str, Any] | None = None,
        settings: dict[str, Any] | None = None,
    ) -> None:
        self.name = name
        self.description = description
        self.strategy = strategy
        self.orchestrator_config: dict[str, Any] = orchestrator_config or {}
        self.settings: dict[str, Any] = settings or {}
        self.entities: list[OrchestrationEntity] = []

    def add_entity(
        self,
        entity_type: str,
        agent: Agent | None = None,
        tool: ToolDefinition | None = None,
        role_description: str | None = None,
        config: dict[str, Any] | None = None,
        position: int | None = None,
        agent_tools: dict[str, ToolDefinition] | None = None,
        agent_id: str | None = None,
        run_options: dict[str, Any] | None = None,
    ) -> None:
        """Add an agent or tool entity to this orchestration.

        ``run_options`` are keyword arguments for the agent's run() when the
        orchestration runs it, such as ``fallback_model`` or ``timeout_seconds``.
        A key the orchestration sets itself (``input``, ``session``,
        ``context``, ``tools``, ``max_steps``) or one run() does not accept
        raises ValueError. A ``timeout_seconds`` ends that agent's run only.
        """
        entity = OrchestrationEntity(
            entity_type=entity_type,
            agent=agent,
            tool=tool,
            role_description=role_description,
            config=config or {},
            position=position,
            agent_tools=agent_tools,
            agent_id=agent_id,
            run_options=run_options,
        )
        self.entities.append(entity)

    def run(
        self,
        input: str,
        session: OrchestrationSession | None = None,
        context: ExecutionContext | None = None,
        history: list[dict] | None = None,
        on_delegate_complete: Callable[[dict], None] | None = None,
        hooks: list | None = None,
    ) -> OrchestrationOutput:
        """Execute the orchestration with the given input."""
        from agentic.orchestration.engine import get_strategy_engine

        engine = get_strategy_engine(self.strategy)
        return engine.execute(
            self,
            input,
            session,
            context,
            history=history,
            on_delegate_complete=on_delegate_complete,
            hooks=hooks,
        )

    async def arun(
        self,
        input: str,
        session: OrchestrationSession | None = None,
        context: ExecutionContext | None = None,
    ) -> OrchestrationOutput:
        """Execute the orchestration asynchronously. Not yet implemented."""
        raise NotImplementedError("Orchestration.arun() is not yet implemented.")

    def __repr__(self) -> str:
        return (
            f"Orchestration(name={self.name!r}, strategy={self.strategy!r}, "
            f"entities={len(self.entities)})"
        )
