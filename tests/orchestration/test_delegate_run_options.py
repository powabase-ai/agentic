"""A delegated agent runs with its own run settings.

``DelegateTool.run_options`` (and ``OrchestrationEntity.run_options``, which
the strategies pass on) reach the delegated agent's ``run()``, so settings
such as a fallback model or a timeout are not lost when an orchestration runs
the agent.
"""

from unittest.mock import patch

import pytest

from agentic import Agent
from agentic.agent.output import AgentOutput
from agentic.agent.tools import DelegateTool
from agentic.execution.context import ExecutionContext
from agentic.execution.status import ExecutionStatus
from agentic.orchestration.engine import get_strategy_engine
from agentic.orchestration.orchestration import Orchestration
from agentic.orchestration.strategies import _build_delegate_tools

OPTIONS = {"fallback_model": "gpt-4o", "timeout_seconds": 30}


def _done(*args, **kwargs):
    return AgentOutput(execution_id="x", status=ExecutionStatus.COMPLETED, content="ok")


def _agent(name="claims"):
    return Agent(model="gpt-4o-mini", system_prompt="s", name=name)


class TestDelegateToolRunOptions:
    def test_run_options_reach_the_agents_run(self):
        tool = DelegateTool(name="d", description="d", agent=_agent(), run_options=OPTIONS)

        with patch.object(Agent, "run", side_effect=_done) as run:
            tool.execute({"task": "t"}, ExecutionContext())

        kwargs = run.call_args.kwargs
        assert (kwargs["fallback_model"], kwargs["timeout_seconds"]) == ("gpt-4o", 30)
        assert kwargs["max_steps"] == tool.max_steps

    def test_no_run_options_by_default(self):
        tool = DelegateTool(name="d", description="d", agent=_agent())

        with patch.object(Agent, "run", side_effect=_done) as run:
            tool.execute({"task": "t"}, ExecutionContext())

        assert "fallback_model" not in run.call_args.kwargs

    @pytest.mark.parametrize("key", ["input", "session", "context", "tools", "max_steps"])
    def test_the_delegations_own_arguments_cannot_be_set(self, key):
        with pytest.raises(ValueError, match=key):
            DelegateTool(name="d", description="d", agent=_agent(), run_options={key: 1})


class TestEntitiesCarryRunOptions:
    def test_supervisor_delegate_tools_get_the_entitys_options(self):
        orch = Orchestration(name="o", description="d")
        orch.add_entity(entity_type="agent", agent=_agent(), run_options=OPTIONS)

        [tool] = _build_delegate_tools(orch.entities).values()

        assert tool.run_options == OPTIONS

    @pytest.mark.parametrize("strategy", ["sequential", "parallel"])
    def test_sequential_and_parallel_pass_the_options(self, strategy):
        orch = Orchestration(name="o", description="d", strategy=strategy)
        orch.add_entity(entity_type="agent", agent=_agent(), position=0, run_options=OPTIONS)

        with patch.object(Agent, "run", side_effect=_done) as run:
            get_strategy_engine(strategy).execute(orch, "go", None, ExecutionContext())

        assert run.call_args.kwargs["fallback_model"] == "gpt-4o"
        assert run.call_args.kwargs["timeout_seconds"] == 30
