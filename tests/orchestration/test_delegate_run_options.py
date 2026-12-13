"""A delegated agent runs with its own run settings.

``DelegateTool.run_options`` (and ``OrchestrationEntity.run_options``, which
the strategies pass on) reach the delegated agent's ``run()``, so settings
such as a fallback model or a timeout are not lost when an orchestration runs
the agent.
"""

import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agentic import Agent
from agentic.agent.output import AgentOutput
from agentic.agent.tools import RESERVED_RUN_OPTIONS, DelegateTool
from agentic.execution.context import ExecutionContext
from agentic.execution.status import ExecutionStatus
from agentic.orchestration.engine import get_strategy_engine
from agentic.orchestration.orchestration import Orchestration, OrchestrationEntity
from agentic.orchestration.strategies import _build_delegate_tools

OPTIONS = {"fallback_model": "gpt-4o", "timeout_seconds": 30}


def _done(*args, **kwargs):
    return AgentOutput(execution_id="x", status=ExecutionStatus.COMPLETED, content="ok")


def _agent(name="claims"):
    return Agent(model="gpt-4o-mini", system_prompt=f"You are {name}.", name=name)


def _answer(content, tool_calls=None):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content, role="assistant", tool_calls=tool_calls),
                finish_reason="tool_calls" if tool_calls else "stop",
            )
        ],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


def _delegation(tool_name, task):
    call = SimpleNamespace(
        id="call_1",
        type="function",
        function=SimpleNamespace(name=tool_name, arguments=json.dumps({"task": task})),
    )
    return _answer(None, tool_calls=[call])


def _system_prompt(completion_kwargs):
    return next(m["content"] for m in completion_kwargs["messages"] if m["role"] == "system")


def _recording_run(calls, run):
    """An Agent.run stand-in that notes each agent's keyword arguments."""

    def recording_run(agent, *args, **kwargs):
        calls[agent.name] = kwargs
        return run(agent, *args, **kwargs)

    return recording_run


def _own_options(run_kwargs):
    """The run() arguments that are not the delegation's own."""
    return {k: v for k, v in run_kwargs.items() if k not in RESERVED_RUN_OPTIONS}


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

    @pytest.mark.parametrize("key", ["temperature", "reasoning_effort", "timeout"])
    def test_a_key_run_does_not_accept_is_rejected(self, key):
        """Such a key would otherwise raise TypeError on every delegation."""
        with pytest.raises(ValueError, match=rf"'{key}'.*timeout_seconds"):
            DelegateTool(name="d", description="d", agent=_agent(), run_options={key: 1})

    def test_every_other_run_argument_is_accepted(self):
        options = {
            "fallback_model": "gpt-4o",
            "tool_rules": {},
            "hooks": [],
            "response_format": {"type": "json_object"},
            "timeout_seconds": 30,
        }

        tool = DelegateTool(name="d", description="d", agent=_agent(), run_options=options)

        assert tool.run_options == options

    def test_an_agent_whose_run_takes_more_can_be_given_more(self):
        class Planner(Agent):
            def run(self, input, plan_depth=1, **kwargs):
                return super().run(input, **kwargs)

        planner = Planner(model="gpt-4o-mini", system_prompt="s", name="planner")

        tool = DelegateTool(
            name="d", description="d", agent=planner, run_options={"plan_depth": 2}
        )

        assert tool.run_options == {"plan_depth": 2}

    def test_the_tool_keeps_its_own_copy(self):
        options = {"fallback_model": "gpt-4o"}
        tool = DelegateTool(name="d", description="d", agent=_agent(), run_options=options)

        options["max_steps"] = 3
        options["fallback_model"] = "other"

        assert tool.run_options == {"fallback_model": "gpt-4o"}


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

    @pytest.mark.parametrize("strategy", ["sequential", "parallel"])
    def test_each_entity_runs_with_only_its_own_options(self, strategy):
        orch = Orchestration(name="o", description="d", strategy=strategy)
        orch.add_entity(
            entity_type="agent",
            agent=_agent("alpha"),
            position=0,
            run_options={"fallback_model": "gpt-4o"},
        )
        orch.add_entity(
            entity_type="agent",
            agent=_agent("beta"),
            position=1,
            run_options={"timeout_seconds": 30},
        )
        orch.add_entity(entity_type="agent", agent=_agent("gamma"), position=2)
        calls = {}

        with patch.object(Agent, "run", autospec=True, side_effect=_recording_run(calls, _done)):
            get_strategy_engine(strategy).execute(orch, "go", None, ExecutionContext())

        assert _own_options(calls["alpha"]) == {"fallback_model": "gpt-4o"}
        assert _own_options(calls["beta"]) == {"timeout_seconds": 30}
        assert _own_options(calls["gamma"]) == {}

    def test_the_entity_keeps_its_own_copy(self):
        options = {"fallback_model": "gpt-4o"}
        entity = OrchestrationEntity(entity_type="agent", agent=_agent(), run_options=options)

        options["max_steps"] = 3

        assert entity.run_options == {"fallback_model": "gpt-4o"}


class TestEntityRunOptionsAreChecked:
    """Sequential and parallel never build a DelegateTool, so the check runs
    where the options are set, whatever the strategy."""

    @pytest.mark.parametrize("strategy", ["supervisor", "sequential", "parallel"])
    @pytest.mark.parametrize("key", ["max_steps", "session", "temperature"])
    def test_add_entity_rejects_a_reserved_or_unknown_key(self, strategy, key):
        orch = Orchestration(name="o", description="d", strategy=strategy)

        with pytest.raises(ValueError, match=key):
            orch.add_entity(entity_type="agent", agent=_agent(), run_options={key: 3})

        assert orch.entities == []

    @pytest.mark.parametrize("key", ["max_steps", "temperature"])
    def test_an_entity_built_directly_is_checked_too(self, key):
        with pytest.raises(ValueError, match=key):
            OrchestrationEntity(entity_type="agent", agent=_agent(), run_options={key: 3})


class TestSupervisorRun:
    @patch("agentic.agent.agent.litellm")
    def test_each_delegate_runs_with_only_its_own_options(self, mock_litellm):
        mock_litellm.completion.side_effect = [
            _delegation("delegate_to_alpha", "first"),  # supervisor
            _answer("alpha done"),
            _delegation("delegate_to_beta", "second"),  # supervisor
            _answer("beta done"),
            _answer("Both done."),  # supervisor
        ]
        orch = Orchestration(name="o", description="d", strategy="supervisor")
        orch.add_entity(
            entity_type="agent", agent=_agent("alpha"), run_options={"fallback_model": "gpt-4o"}
        )
        orch.add_entity(
            entity_type="agent", agent=_agent("beta"), run_options={"timeout_seconds": 30}
        )
        calls = {}

        with patch.object(
            Agent, "run", autospec=True, side_effect=_recording_run(calls, Agent.run)
        ):
            output = get_strategy_engine("supervisor").execute(orch, "go", None, ExecutionContext())

        assert output.content == "Both done."
        assert _own_options(calls["alpha"]) == {"fallback_model": "gpt-4o"}
        assert _own_options(calls["beta"]) == {"timeout_seconds": 30}
        # The supervisor's own run takes none of them.
        assert _own_options(calls["o_orchestrator"]) == {"hooks": None}


class TestADelegatesTimeoutIsItsOwn:
    """A delegate's ``timeout_seconds`` ends that delegate. The run that
    delegated, and the agents running beside it, go on."""

    @staticmethod
    def _slow_llm(seconds, slow=("You are alpha.",)):
        def completion(**kwargs):
            if _system_prompt(kwargs) in slow:
                time.sleep(seconds)
            return _answer("done")

        return completion

    @patch("agentic.agent.agent.litellm")
    def test_a_timed_out_delegate_does_not_abort_its_parent(self, mock_litellm):
        mock_litellm.completion.side_effect = self._slow_llm(0.3)
        parent = ExecutionContext(abort_signal=threading.Event())
        runs = []
        tool = DelegateTool(
            name="d",
            description="d",
            agent=_agent("alpha"),
            run_options={"timeout_seconds": 0.05},
            on_run_complete=runs.append,
        )

        tool.execute({"task": "t"}, parent)

        assert runs[0]["status"] == ExecutionStatus.CANCELLED  # it did time out
        assert parent.is_aborted is False

    @patch("agentic.agent.agent.litellm")
    def test_aborting_the_parent_still_stops_a_delegate_with_a_timeout(self, mock_litellm):
        parent = ExecutionContext(abort_signal=threading.Event())

        def completion(**kwargs):
            parent.abort_signal.set()  # the host cancels while the delegate works
            return _answer("done")

        mock_litellm.completion.side_effect = completion
        runs = []
        tool = DelegateTool(
            name="d",
            description="d",
            agent=_agent("alpha"),
            run_options={"timeout_seconds": 30},
            on_run_complete=runs.append,
        )

        tool.execute({"task": "t"}, parent)

        assert runs[0]["status"] == ExecutionStatus.CANCELLED

    @patch("agentic.agent.agent.litellm")
    def test_supervisor_goes_on_after_a_delegate_times_out(self, mock_litellm):
        def completion(**kwargs):
            if _system_prompt(kwargs) == "You are alpha.":
                time.sleep(0.3)
                return _answer("late")
            if any(m["role"] == "tool" for m in kwargs["messages"]):
                return _answer("Alpha did not finish.")
            return _delegation("delegate_to_alpha", "first")

        mock_litellm.completion.side_effect = completion
        orch = Orchestration(name="o", description="d", strategy="supervisor")
        orch.add_entity(
            entity_type="agent", agent=_agent("alpha"), run_options={"timeout_seconds": 0.05}
        )
        ctx = ExecutionContext(abort_signal=threading.Event())

        output = get_strategy_engine("supervisor").execute(orch, "go", None, ctx)

        assert ctx.is_aborted is False
        assert (output.status, output.content) == (
            ExecutionStatus.COMPLETED,
            "Alpha did not finish.",
        )

    @patch("agentic.agent.agent.litellm")
    def test_sequential_step_timeout_does_not_abort_the_orchestration(self, mock_litellm):
        mock_litellm.completion.side_effect = self._slow_llm(0.3)
        orch = Orchestration(name="o", description="d", strategy="sequential")
        orch.add_entity(
            entity_type="agent",
            agent=_agent("alpha"),
            position=0,
            run_options={"timeout_seconds": 0.05},
        )
        ctx = ExecutionContext(abort_signal=threading.Event())

        output = get_strategy_engine("sequential").execute(orch, "go", None, ctx)

        assert output.status == ExecutionStatus.FAILED  # the step did time out
        assert "alpha" in output.error
        assert ctx.is_aborted is False

    @patch("agentic.agent.agent.litellm")
    def test_parallel_agent_timeout_does_not_stop_its_siblings(self, mock_litellm):
        # Both take 0.3s; only alpha has a timeout.
        mock_litellm.completion.side_effect = self._slow_llm(
            0.3, slow=("You are alpha.", "You are beta.")
        )
        orch = Orchestration(name="o", description="d", strategy="parallel")
        orch.add_entity(
            entity_type="agent",
            agent=_agent("alpha"),
            position=0,
            run_options={"timeout_seconds": 0.05},
        )
        orch.add_entity(entity_type="agent", agent=_agent("beta"), position=1)
        ctx = ExecutionContext(abort_signal=threading.Event())
        statuses = {}

        output = get_strategy_engine("parallel").execute(
            orch,
            "go",
            None,
            ctx,
            on_delegate_complete=lambda run: statuses.update({run["agent_name"]: run["status"]}),
        )

        assert statuses == {
            "alpha": ExecutionStatus.CANCELLED,
            "beta": ExecutionStatus.COMPLETED,
        }
        assert (output.status, output.error) == (ExecutionStatus.FAILED, "Agents failed: alpha")
        assert ctx.is_aborted is False
