"""Every event names the execution that emitted it.

An orchestration's contexts share one ``on_event`` callback, so the host
receives the supervisor's and every delegated agent's events on one stream.
Each event carries ``execution_id`` and ``depth``, and a delegated agent's
events also its ``agent_name`` and ``agent_id``.
"""

from unittest.mock import patch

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
    usage_chunk,
)


def _answer_stream(text):
    return fake_stream(
        role_chunk(),
        *content_chunks(text, fragments=2),
        finish_chunk("stop"),
        usage_chunk(prompt_tokens=10, completion_tokens=5),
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

        ctx.emit_event({"type": "doom_loop_warning", "execution_id": "other"})

        assert events[0]["execution_id"] == "other"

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
        assert started["agent_id"] == completed["agent_id"] == "agent-7"
        assert (started["execution_id"], started["depth"]) == ("run-1", 0)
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
