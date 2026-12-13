"""Every event names the execution that emitted it.

An orchestration's contexts share one ``on_event`` callback, so the host
receives the supervisor's and every delegated agent's events on one stream.
Each event carries ``execution_id`` and ``depth``, and a delegated agent's
events also its ``agent_name`` and ``agent_id``. Those four keys always name
the emitter: a delegation event names the delegate with ``agent`` and
``child_agent_id`` instead.
"""

import ast
import threading
from pathlib import Path
from unittest.mock import patch

import agentic

from agentic import Agent
from agentic.agent.tools import DelegateTool
from agentic.execution.context import ExecutionContext
from agentic.orchestration.engine import get_strategy_engine
from agentic.orchestration.orchestration import Orchestration
from tests.fixtures.streams import (
    content_chunks,
    fake_stream,
    finish_chunk,
    role_chunk,
    tool_call_chunks,
    usage_chunk,
)

# The keys ExecutionContext stamps on every event.
STAMPED_KEYS = {"execution_id", "depth", "agent_name", "agent_id"}


def _answer_stream(text):
    return fake_stream(
        role_chunk(),
        *content_chunks(text, fragments=2),
        finish_chunk("stop"),
        usage_chunk(prompt_tokens=10, completion_tokens=5),
    )


def _delegating_stream(tool_name, task, say=""):
    """A step that calls one delegate tool, after optional prose."""
    return fake_stream(
        role_chunk(),
        *(content_chunks(say, fragments=2) if say else []),
        *tool_call_chunks(tool_name, {"task": task}),
        finish_chunk("tool_calls"),
        usage_chunk(prompt_tokens=10, completion_tokens=5),
    )


def _system_prompt(completion_kwargs):
    return next(m["content"] for m in completion_kwargs["messages"] if m["role"] == "system")


def _emitter(event):
    return (event["depth"], event.get("agent_name"), event.get("agent_id"))


def _text(events, execution_id):
    return "".join(
        e["delta"]
        for e in events
        if e["type"] == "content_delta" and e["execution_id"] == execution_id
    )


class TestContextStamping:
    def test_top_level_events_carry_execution_id_and_depth(self):
        events = []
        ctx = ExecutionContext(execution_id="run-1", on_event=events.append)

        ctx.emit_event({"type": "step_started", "step": 1})
        ctx.emit_delta_event({"type": "content_delta", "delta": "hi"})

        assert [(e["execution_id"], e["depth"]) for e in events] == [("run-1", 0), ("run-1", 0)]
        assert all("agent_name" not in e and "agent_id" not in e for e in events)
        assert "seq" not in events[1]

    def test_child_events_name_the_delegated_agent(self):
        events = []
        parent = ExecutionContext(execution_id="run-1", on_event=events.append)
        child = parent.child_context(agent_name="claims", agent_id="agent-7")

        child.emit_delta_event({"type": "content_delta", "delta": "hi"})

        [event] = events
        assert event["execution_id"] == child.execution_id
        assert (event["depth"], event["agent_name"], event["agent_id"]) == (1, "claims", "agent-7")

    def test_keys_an_event_already_has_are_kept(self):
        events = []
        ctx = ExecutionContext(execution_id="run-1", on_event=events.append)

        ctx.emit_event({"type": "my_tool_progress", "execution_id": "other"})

        assert events[0]["execution_id"] == "other"

    def test_no_library_event_sets_a_stamped_key_itself(self):
        """The stamp keeps a key an event already has, so a library event that
        set one itself could name something other than its emitter."""
        offenders = []
        for path in sorted(Path(agentic.__file__).parent.rglob("*.py")):
            for node in ast.walk(ast.parse(path.read_text())):
                if not (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr in ("emit_event", "emit_delta_event")
                    and node.args
                    and isinstance(node.args[0], ast.Dict)
                ):
                    continue
                keys = {k.value for k in node.args[0].keys if isinstance(k, ast.Constant)}
                if keys & STAMPED_KEYS:
                    offenders.append(f"{path.name}:{node.lineno} {sorted(keys & STAMPED_KEYS)}")

        assert offenders == []

    def test_with_metadata_keeps_the_agent(self):
        child = ExecutionContext(execution_id="run-1").child_context(
            agent_name="claims", agent_id="agent-7"
        )

        copy = child.with_metadata(k="v")

        assert (copy.agent_name, copy.agent_id) == ("claims", "agent-7")


class TestDelegatedStream:
    @patch("agentic.agent.agent.litellm")
    def test_a_delegates_deltas_name_it(self, mock_litellm, monkeypatch):
        monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "true")
        mock_litellm.completion.return_value = _answer_stream("Claim approved.")
        events = []
        ctx = ExecutionContext(execution_id="run-1", on_event=events.append)
        tool = DelegateTool(
            name="delegate_to_claims",
            description="Claims specialist",
            agent=Agent(model="gpt-4o-mini", system_prompt="You handle claims.", name="claims"),
            agent_id="agent-7",
        )

        tool.execute({"task": "Check claim 123"}, ctx)

        started = next(e for e in events if e["type"] == "delegation_started")
        completed = next(e for e in events if e["type"] == "delegation_completed")
        assert started["child_agent_id"] == completed["child_agent_id"] == "agent-7"
        assert started["agent"] == completed["agent"] == "claims"
        # The parent emits both: they carry its stamp, and it is no delegate.
        for event in (started, completed):
            assert (event["execution_id"], event["depth"]) == ("run-1", 0)
            assert "agent_name" not in event and "agent_id" not in event
        deltas = [e for e in events if e["type"] == "content_delta"]
        assert "".join(d["delta"] for d in deltas) == "Claim approved."
        for d in deltas:
            assert d["execution_id"] == started["child_execution_id"]
            assert (d["depth"], d["agent_name"], d["agent_id"], d["step"]) == (
                1,
                "claims",
                "agent-7",
                1,
            )

    @patch("agentic.agent.agent.litellm")
    def test_a_delegate_without_an_id_is_named_only(self, mock_litellm, monkeypatch):
        monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "true")
        mock_litellm.completion.return_value = _answer_stream("Claim approved.")
        events = []
        ctx = ExecutionContext(execution_id="run-1", on_event=events.append)
        tool = DelegateTool(
            name="delegate_to_claims",
            description="Claims specialist",
            agent=Agent(model="gpt-4o-mini", system_prompt="You handle claims.", name="claims"),
        )

        tool.execute({"task": "Check claim 123"}, ctx)

        started = next(e for e in events if e["type"] == "delegation_started")
        completed = next(e for e in events if e["type"] == "delegation_completed")
        assert started["child_agent_id"] is None and completed["child_agent_id"] is None
        deltas = [e for e in events if e["type"] == "content_delta"]
        assert deltas
        assert {(d["depth"], d["agent_name"]) for d in deltas} == {(1, "claims")}
        assert all("agent_id" not in e for e in events)

    @patch("agentic.agent.agent.litellm")
    def test_nested_delegation_names_each_emitter(self, mock_litellm, monkeypatch):
        """root -> claims -> fraud: the delegation events claims emits about
        fraud carry claims' stamp, and name fraud as the child."""
        monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "true")
        mock_litellm.completion.side_effect = [
            _delegating_stream("delegate_to_fraud", "Score claim 123"),  # claims, step 1
            _answer_stream("Low risk."),  # fraud
            _answer_stream("Claim approved."),  # claims, step 2
        ]
        fraud = DelegateTool(
            name="delegate_to_fraud",
            description="Fraud specialist",
            agent=Agent(model="gpt-4o-mini", system_prompt="You score fraud risk.", name="fraud"),
            agent_id="agent-9",
        )
        claims = DelegateTool(
            name="delegate_to_claims",
            description="Claims specialist",
            agent=Agent(model="gpt-4o-mini", system_prompt="You handle claims.", name="claims"),
            agent_tools={"delegate_to_fraud": fraud},
            agent_id="agent-7",
        )
        events = []
        ctx = ExecutionContext(execution_id="run-1", on_event=events.append)

        claims.execute({"task": "Check claim 123"}, ctx)

        outer, inner = [e for e in events if e["type"] == "delegation_started"]
        claims_run, fraud_run = outer["child_execution_id"], inner["child_execution_id"]
        for kind in ("delegation_started", "delegation_completed"):
            by_emitter = {e["execution_id"]: e for e in events if e["type"] == kind}
            assert set(by_emitter) == {"run-1", claims_run}, kind
            root_event, claims_event = by_emitter["run-1"], by_emitter[claims_run]
            assert _emitter(root_event) == (0, None, None), kind
            assert "agent_name" not in root_event and "agent_id" not in root_event, kind
            assert (
                root_event["agent"],
                root_event["child_agent_id"],
                root_event["child_execution_id"],
            ) == ("claims", "agent-7", claims_run), kind
            assert _emitter(claims_event) == (1, "claims", "agent-7"), kind
            assert (
                claims_event["agent"],
                claims_event["child_agent_id"],
                claims_event["child_execution_id"],
            ) == ("fraud", "agent-9", fraud_run), kind

        # Grouping the stream by execution gives one emitter per group.
        emitters = {}
        for e in events:
            emitters.setdefault(e["execution_id"], set()).add(_emitter(e))
        assert emitters == {
            "run-1": {(0, None, None)},
            claims_run: {(1, "claims", "agent-7")},
            fraud_run: {(2, "fraud", "agent-9")},
        }
        assert _text(events, fraud_run) == "Low risk."
        assert _text(events, claims_run) == "Claim approved."


class TestSupervisorRun:
    @patch("agentic.agent.agent.litellm")
    def test_supervisor_events_are_top_level_and_a_delegates_are_named(
        self, mock_litellm, monkeypatch
    ):
        monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "true")
        mock_litellm.completion.side_effect = [
            _delegating_stream("delegate_to_alpha", "Find the figure", say="Asking alpha. "),
            _answer_stream("The figure is 42."),  # alpha
            _answer_stream("Alpha says 42."),  # the supervisor's answer
        ]
        orch = Orchestration(name="o", description="d", strategy="supervisor")
        orch.add_entity(
            entity_type="agent",
            agent=Agent(model="gpt-4o-mini", system_prompt="a", name="alpha"),
            position=0,
            agent_id="agent-a",
        )
        events = []
        ctx = ExecutionContext(execution_id="run-1", on_event=events.append)

        output = get_strategy_engine("supervisor").execute(orch, "go", None, ctx)

        assert output.content == "Alpha says 42."
        started = next(e for e in events if e["type"] == "delegation_started")
        completed = next(e for e in events if e["type"] == "delegation_completed")
        alpha_run = started["child_execution_id"]
        for event in (started, completed):
            assert (event["agent"], event["child_agent_id"]) == ("alpha", "agent-a")
        emitters = {}
        for e in events:
            emitters.setdefault(e["execution_id"], set()).add(_emitter(e))
        assert emitters == {"run-1": {(0, None, None)}, alpha_run: {(1, "alpha", "agent-a")}}
        top_level = [e for e in events if e["execution_id"] == "run-1"]
        assert all("agent_name" not in e and "agent_id" not in e for e in top_level)
        assert _text(events, "run-1") == "Asking alpha. Alpha says 42."
        assert _text(events, alpha_run) == "The figure is 42."
        assert {e["type"] for e in top_level} >= {
            "orchestration_started",
            "content_delta",
            "delegation_started",
            "delegation_completed",
            "orchestration_completed",
        }


class TestStrategiesNameTheirAgents:
    @patch("agentic.agent.agent.litellm")
    def test_sequential_and_parallel_children_are_named(self, mock_litellm, monkeypatch):
        monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "true")
        for strategy in ("sequential", "parallel"):
            mock_litellm.completion.side_effect = lambda **kw: _answer_stream("Done.")
            orch = Orchestration(name="o", description="d", strategy=strategy)
            orch.add_entity(
                entity_type="agent",
                agent=Agent(model="gpt-4o-mini", system_prompt="a", name="alpha"),
                position=0,
                agent_id="agent-a",
            )
            events = []
            ctx = ExecutionContext(execution_id="run-1", on_event=events.append)

            get_strategy_engine(strategy).execute(orch, "go", None, ctx)

            deltas = [e for e in events if e["type"] == "content_delta"]
            assert deltas, strategy
            assert {(d["agent_name"], d["agent_id"], d["depth"]) for d in deltas} == {
                ("alpha", "agent-a", 1)
            }, strategy

    @patch("agentic.agent.agent.litellm")
    def test_parallel_agents_interleaved_deltas_stay_apart(self, mock_litellm, monkeypatch):
        monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "true")
        answers = {"You are alpha.": "alpha one two", "You are beta.": "beta three 45"}
        # Both agents wait for each other before every fragment, so their
        # deltas reach the shared callback in turns.
        in_step = threading.Barrier(2, timeout=10)

        def in_step_stream(text):
            yield role_chunk()
            for chunk in content_chunks(text, fragments=3):
                in_step.wait()
                yield chunk
            yield finish_chunk("stop")
            yield usage_chunk(prompt_tokens=10, completion_tokens=5)

        def completion(**kwargs):
            answer = answers.get(_system_prompt(kwargs))
            return in_step_stream(answer) if answer else _answer_stream("Merged.")

        mock_litellm.completion.side_effect = completion
        orch = Orchestration(name="o", description="d", strategy="parallel")
        for position, (name, agent_id) in enumerate([("alpha", "agent-a"), ("beta", "agent-b")]):
            orch.add_entity(
                entity_type="agent",
                agent=Agent(model="gpt-4o-mini", system_prompt=f"You are {name}.", name=name),
                position=position,
                agent_id=agent_id,
            )
        events = []
        lock = threading.Lock()

        def on_event(event):
            with lock:
                events.append(event)

        ctx = ExecutionContext(execution_id="run-1", on_event=on_event)

        output = get_strategy_engine("parallel").execute(orch, "go", None, ctx)

        assert output.content == "Merged."
        deltas = [e for e in events if e["type"] == "content_delta"]
        delegated = [d for d in deltas if d["depth"] == 1]
        runs = {}
        for d in delegated:
            runs.setdefault((d["agent_name"], d["agent_id"]), set()).add(d["execution_id"])
        assert set(runs) == {("alpha", "agent-a"), ("beta", "agent-b")}
        (alpha_run,), (beta_run,) = runs[("alpha", "agent-a")], runs[("beta", "agent-b")]
        assert len({alpha_run, beta_run, "run-1"}) == 3
        assert _text(events, alpha_run) == "alpha one two"
        assert _text(events, beta_run) == "beta three 45"
        # They did interleave: neither agent's deltas arrived as one block.
        order = [d["agent_name"] for d in delegated]
        assert order not in (sorted(order), sorted(order, reverse=True)), order
        # The merge step runs in the orchestration's own context.
        merged = [d for d in deltas if d["depth"] == 0]
        assert _text(events, "run-1") == "Merged."
        assert all("agent_name" not in d and "agent_id" not in d for d in merged)
