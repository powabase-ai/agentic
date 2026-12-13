import threading

from agentic.execution.context import ExecutionContext


class TestAbortSignal:
    def test_not_aborted_by_default(self):
        ctx = ExecutionContext()
        assert ctx.is_aborted is False

    def test_not_aborted_without_signal(self):
        ctx = ExecutionContext(abort_signal=None)
        assert ctx.is_aborted is False

    def test_aborted_when_signal_set(self):
        signal = threading.Event()
        ctx = ExecutionContext(abort_signal=signal)
        assert ctx.is_aborted is False
        signal.set()
        assert ctx.is_aborted is True

    def test_child_inherits_abort_signal(self):
        signal = threading.Event()
        ctx = ExecutionContext(execution_id="parent", abort_signal=signal)
        child = ctx.child_context()
        assert child.abort_signal is signal
        signal.set()
        assert child.is_aborted is True

    def test_with_metadata_inherits_abort_signal(self):
        signal = threading.Event()
        ctx = ExecutionContext(execution_id="parent", abort_signal=signal)
        new_ctx = ctx.with_metadata(foo="bar")
        assert new_ctx.abort_signal is signal


class TestChildWithItsOwnAbortSignal:
    """``child_context(own_abort_signal=True)``: the child can be aborted
    alone, and is still aborted with its parent."""

    def test_aborting_the_child_leaves_the_parent_running(self):
        parent = ExecutionContext(abort_signal=threading.Event())
        child = parent.child_context(own_abort_signal=True)

        child.abort_signal.set()

        assert child.is_aborted is True
        assert parent.is_aborted is False

    def test_aborting_the_parent_aborts_the_child(self):
        parent = ExecutionContext(abort_signal=threading.Event())
        child = parent.child_context(own_abort_signal=True)
        grandchild = child.child_context(own_abort_signal=True)
        assert child.is_aborted is False and grandchild.is_aborted is False

        parent.abort_signal.set()

        assert child.is_aborted is True and grandchild.is_aborted is True
        assert child.abort_signal.is_set() and grandchild.abort_signal.is_set()

    def test_waiting_on_the_child_signal_ends_when_the_parent_aborts(self):
        parent = ExecutionContext(abort_signal=threading.Event())
        child = parent.child_context(own_abort_signal=True)
        assert child.abort_signal.wait(0.01) is False

        threading.Timer(0.05, parent.abort_signal.set).start()

        assert child.abort_signal.wait(5) is True

    def test_a_parent_without_a_signal_gives_the_child_none(self):
        child = ExecutionContext().child_context(own_abort_signal=True)

        assert child.abort_signal is None
        assert child.is_aborted is False

    def test_siblings_with_their_own_signals_are_independent(self):
        parent = ExecutionContext(abort_signal=threading.Event())
        first = parent.child_context(own_abort_signal=True)
        second = parent.child_context(own_abort_signal=True)

        first.abort_signal.set()

        assert second.is_aborted is False
