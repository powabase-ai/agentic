"""Code blocks are off unless the operator enables them."""

import pytest

from agentic.workflow.block import BlockInput
from agentic.workflow.blocks import CodeBlocksDisabledError as exported_error
from agentic.workflow.blocks import code_blocks_enabled as exported_helper
from agentic.workflow.blocks.function import (
    CODE_BLOCKS_DISABLED_MESSAGE,
    CODE_BLOCKS_ENABLED_ENV,
    CodeBlocksDisabledError,
    FunctionBlock,
    code_blocks_enabled,
)

# Code that would leave a trace if it ran: it imports os and sets a variable.
_CODE = "import os\noutput = 'ran'"


async def _run(code: str = _CODE):
    block = FunctionBlock(config={"code": code})
    return await block.execute(BlockInput(block_outputs={}))


def test_helper_is_exported_from_blocks_package():
    assert exported_helper is code_blocks_enabled
    assert exported_error is CodeBlocksDisabledError
    assert issubclass(CodeBlocksDisabledError, RuntimeError)


def test_off_when_unset(monkeypatch):
    monkeypatch.delenv(CODE_BLOCKS_ENABLED_ENV, raising=False)
    assert code_blocks_enabled() is False


@pytest.mark.asyncio
async def test_block_refuses_to_run_by_default(monkeypatch):
    monkeypatch.delenv(CODE_BLOCKS_ENABLED_ENV, raising=False)
    with pytest.raises(CodeBlocksDisabledError) as exc:
        await _run()
    assert str(exc.value) == CODE_BLOCKS_DISABLED_MESSAGE
    assert CODE_BLOCKS_ENABLED_ENV in str(exc.value)


@pytest.mark.asyncio
async def test_disabled_block_imports_and_executes_nothing(monkeypatch):
    monkeypatch.delenv(CODE_BLOCKS_ENABLED_ENV, raising=False)

    def _boom(*_args, **_kwargs):
        raise AssertionError("nothing may be imported or executed")

    monkeypatch.setattr("agentic.workflow.blocks.function._load_imports", _boom)
    monkeypatch.setattr("agentic.workflow.blocks.function._load_custom_packages", _boom)
    monkeypatch.setattr(
        "agentic.workflow.blocks.function.importlib.import_module", _boom
    )
    with pytest.raises(CodeBlocksDisabledError):
        await _run()


@pytest.mark.asyncio
async def test_empty_code_is_refused_too(monkeypatch):
    # An empty code block used to succeed; with the gate off it fails too.
    monkeypatch.delenv(CODE_BLOCKS_ENABLED_ENV, raising=False)
    with pytest.raises(CodeBlocksDisabledError):
        await _run("")


@pytest.mark.parametrize(
    "value", ["1", "true", "TRUE", "True", "yes", "YES", "on", "On", " true "]
)
def test_truthy_values_enable(monkeypatch, value):
    monkeypatch.setenv(CODE_BLOCKS_ENABLED_ENV, value)
    assert code_blocks_enabled() is True


@pytest.mark.parametrize(
    "value", ["", "0", "false", "False", "no", "off", "enabled", "2", "y", "t"]
)
def test_other_values_disable(monkeypatch, value):
    monkeypatch.setenv(CODE_BLOCKS_ENABLED_ENV, value)
    assert code_blocks_enabled() is False


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ["0", "false", "no", "off", "nonsense"])
async def test_block_refuses_with_falsey_value(monkeypatch, value):
    monkeypatch.setenv(CODE_BLOCKS_ENABLED_ENV, value)
    with pytest.raises(CodeBlocksDisabledError, match="disabled"):
        await _run()


@pytest.mark.asyncio
async def test_block_runs_when_explicitly_enabled(monkeypatch):
    monkeypatch.setenv(CODE_BLOCKS_ENABLED_ENV, "true")
    result = await _run("output = 1 + 1")
    assert result.status != "error"
    assert result.data == {"output": 2}


@pytest.mark.asyncio
async def test_setting_is_read_on_every_run(monkeypatch):
    monkeypatch.setenv(CODE_BLOCKS_ENABLED_ENV, "1")
    assert (await _run("output = 3")).data == {"output": 3}
    monkeypatch.setenv(CODE_BLOCKS_ENABLED_ENV, "0")
    with pytest.raises(CodeBlocksDisabledError):
        await _run("output = 3")


# ─── In a workflow ───────────────────────────────────────────────────────────


def _workflow():
    from agentic.workflow.engine import BlockDefinition, DAGEngine, EdgeDefinition

    blocks = [
        BlockDefinition(id="start", type="starter"),
        BlockDefinition(id="code", type="code", config={"code": _CODE}),
        BlockDefinition(
            id="after", type="response", config={"response": "<code.output>"}
        ),
    ]
    edges = [
        EdgeDefinition(id="e1", source_block_id="start", target_block_id="code"),
        EdgeDefinition(id="e2", source_block_id="code", target_block_id="after"),
    ]
    return DAGEngine(blocks, edges)


async def _events(streaming: bool):
    engine = _workflow()
    run = engine.execute_streaming() if streaming else engine.execute()
    return [event async for event in run]


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_disabled_code_block_stops_the_workflow(monkeypatch, streaming):
    monkeypatch.delenv(CODE_BLOCKS_ENABLED_ENV, raising=False)
    events = await _events(streaming)
    by_block = {(e.block_id, e.type) for e in events}
    assert ("code", "block_error") in by_block
    assert ("code", "block_complete") not in by_block
    # Nothing downstream of the refused block runs.
    assert not any(e.block_id == "after" for e in events)
    error = next(e for e in events if e.type == "block_error")
    assert error.data == {"error": CODE_BLOCKS_DISABLED_MESSAGE}


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_enabled_code_block_runs_downstream(monkeypatch, streaming):
    monkeypatch.setenv(CODE_BLOCKS_ENABLED_ENV, "true")
    events = await _events(streaming)
    assert ("after", "block_complete") in {(e.block_id, e.type) for e in events}
