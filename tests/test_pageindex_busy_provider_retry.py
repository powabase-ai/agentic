"""A provider that answers "busy" is waited out, not failed on.

`_llm_completion` makes every tree-building call of a document's index run,
and one call that raises fails the whole run. litellm's own retry re-sends
immediately, which a provider that is out of capacity (HTTP 503) or rate
limiting (HTTP 429) refuses again within the same second. These refusals
come in short bursts, so `_llm_completion` waits and asks again.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import litellm
import pytest

from agentic.knowledge.indexing._pageindex_lib import utils
from agentic.knowledge.indexing._pageindex_lib.utils import (
    _llm_completion,
    init_llm_semaphore,
    init_reasoning_effort,
    reset_llm_semaphore,
)

ACOMPLETION = "agentic.knowledge.indexing._pageindex_lib.utils.litellm.acompletion"
SLEEP = "agentic.knowledge.indexing._pageindex_lib.utils.asyncio.sleep"


def _fake_response(text: str = "ok"):
    class _C:
        message = type("M", (), {"content": text})
        finish_reason = "stop"

    class _R:
        choices = [_C()]

    return _R()


def _busy():
    return litellm.ServiceUnavailableError(
        message="Error code: 503 - inference capacity exhausted",
        llm_provider="example",
        model="example-model",
    )


async def _always_busy(**_kwargs):
    raise _busy()


def _rate_limited():
    return litellm.RateLimitError(
        message="Error code: 429 - too many requests",
        llm_provider="example",
        model="example-model",
    )


@pytest.fixture(autouse=True)
def _plain_call_context():
    init_reasoning_effort(None)
    reset_llm_semaphore()
    yield
    reset_llm_semaphore()


@pytest.mark.asyncio
@pytest.mark.parametrize("refusal", [_busy, _rate_limited])
async def test_a_busy_refusal_is_waited_out_and_the_call_repeated(refusal):
    acompletion = AsyncMock(side_effect=[refusal(), _fake_response("answer")])
    with patch(ACOMPLETION, new=acompletion), patch(SLEEP, new=AsyncMock()) as sleep:
        content, _ = await _llm_completion(model="gpt-4o", prompt="hi")

    assert content == "answer"
    assert acompletion.await_count == 2
    assert sleep.await_count == 1
    assert sleep.await_args.args[0] > 0


@pytest.mark.asyncio
async def test_a_provider_that_stays_busy_fails_after_waiting_about_a_minute():
    acompletion = AsyncMock(side_effect=_always_busy)
    with patch(ACOMPLETION, new=acompletion), patch(SLEEP, new=AsyncMock()) as sleep:
        with pytest.raises(litellm.ServiceUnavailableError):
            await _llm_completion(model="gpt-4o", prompt="hi")

    assert acompletion.await_count == utils.PAGEINDEX_LLM_BUSY_RETRIES + 1
    waits = [call.args[0] for call in sleep.await_args_list]
    assert len(waits) == utils.PAGEINDEX_LLM_BUSY_RETRIES
    # Long enough to outlast a burst and reach a provider's next capacity
    # window, short enough that a real outage still fails the run promptly.
    assert 45 <= sum(waits) <= 90
    # Each wait is longer than a small one, so a burst is not re-hit at once.
    assert min(waits) >= 1


@pytest.mark.asyncio
async def test_an_error_that_is_not_a_busy_refusal_is_raised_at_once():
    error = litellm.AuthenticationError(
        message="bad key", llm_provider="example", model="example-model"
    )
    acompletion = AsyncMock(side_effect=error)
    with patch(ACOMPLETION, new=acompletion), patch(SLEEP, new=AsyncMock()) as sleep:
        with pytest.raises(litellm.AuthenticationError):
            await _llm_completion(model="gpt-4o", prompt="hi")

    assert acompletion.await_count == 1
    assert sleep.await_count == 0


def _quota_spent():
    return litellm.RateLimitError(
        message=(
            "Error code: 429 - You exceeded your current quota. "
            "{'type': 'insufficient_quota', 'code': 'insufficient_quota'}"
        ),
        llm_provider="example",
        model="example-model",
    )


def _request_too_large():
    return litellm.RateLimitError(
        message="RateLimitError: Request too large for example-model: limit 30000, requested 41250",
        llm_provider="example",
        model="example-model",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("refusal", [_quota_spent, _request_too_large])
async def test_a_refusal_that_no_wait_can_cure_is_raised_at_once(refusal):
    # Both arrive as a rate limit, and neither a spent quota nor an oversized
    # request gets through by asking again a few seconds later.
    acompletion = AsyncMock(side_effect=refusal())
    with patch(ACOMPLETION, new=acompletion), patch(SLEEP, new=AsyncMock()) as sleep:
        with pytest.raises(litellm.RateLimitError):
            await _llm_completion(model="gpt-4o", prompt="hi")

    assert acompletion.await_count == 1
    assert sleep.await_count == 0


@pytest.mark.asyncio
async def test_the_retry_warning_says_what_the_provider_answered(caplog):
    acompletion = AsyncMock(side_effect=[_busy(), _fake_response()])
    with patch(ACOMPLETION, new=acompletion), patch(SLEEP, new=AsyncMock()):
        with caplog.at_level("WARNING", logger=utils.logger.name):
            await _llm_completion(model="gpt-4o", prompt="hi")

    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1
    assert "503" in warnings[0]
    assert "inference capacity exhausted" in warnings[0]
    assert "retry 1 of 5" in warnings[0]


@pytest.mark.asyncio
async def test_an_answer_after_a_wait_is_logged(caplog):
    acompletion = AsyncMock(side_effect=[_busy(), _busy(), _fake_response()])
    with patch(ACOMPLETION, new=acompletion), patch(SLEEP, new=AsyncMock()):
        with caplog.at_level("INFO", logger=utils.logger.name):
            await _llm_completion(model="gpt-4o", prompt="hi")

    infos = [r.getMessage() for r in caplog.records if r.levelname == "INFO"]
    assert any("answered on attempt 3" in m for m in infos)


@pytest.mark.asyncio
async def test_a_call_answered_first_time_logs_nothing_about_waiting(caplog):
    acompletion = AsyncMock(return_value=_fake_response())
    with patch(ACOMPLETION, new=acompletion), patch(SLEEP, new=AsyncMock()):
        with caplog.at_level("INFO", logger=utils.logger.name):
            await _llm_completion(model="gpt-4o", prompt="hi")

    assert [r for r in caplog.records if "attempt" in r.getMessage()] == []


@pytest.mark.asyncio
async def test_giving_up_is_logged_with_the_attempts_and_the_time_waited(
    caplog, monkeypatch
):
    monkeypatch.setattr(utils.random, "uniform", lambda a, b: 1.0)
    acompletion = AsyncMock(side_effect=_always_busy)
    with patch(ACOMPLETION, new=acompletion), patch(SLEEP, new=AsyncMock()):
        with caplog.at_level("WARNING", logger=utils.logger.name):
            with pytest.raises(litellm.ServiceUnavailableError):
                await _llm_completion(model="gpt-4o", prompt="hi")

    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert len(errors) == 1
    assert "6 attempts" in errors[0]
    assert "62s" in errors[0]  # 2 + 4 + 8 + 16 + 32
    assert "inference capacity exhausted" in errors[0]


def test_pause_doubles_from_two_seconds_and_caps_at_32(monkeypatch):
    monkeypatch.setattr(utils.random, "uniform", lambda a, b: 1.0)
    assert [utils._busy_retry_delay(n) for n in range(7)] == [2, 4, 8, 16, 32, 32, 32]


def test_pause_is_spread_a_quarter_either_way(monkeypatch):
    seen = []
    monkeypatch.setattr(utils.random, "uniform", lambda a, b: seen.append((a, b)) or b)
    assert utils._busy_retry_delay(0) == 2.5
    assert seen == [(0.75, 1.25)]


@pytest.mark.asyncio
async def test_the_wait_does_not_hold_a_concurrency_slot():
    # One slot: a call that is waiting to retry must not block the others.
    init_llm_semaphore(1)
    semaphore = utils._llm_semaphore_var.get()
    held_while_waiting: list[bool] = []

    async def _sleep(_seconds):
        held_while_waiting.append(semaphore.locked())

    acompletion = AsyncMock(side_effect=[_busy(), _fake_response()])
    with patch(ACOMPLETION, new=acompletion), patch(SLEEP, new=_sleep):
        await _llm_completion(model="gpt-4o", prompt="hi")

    assert held_while_waiting == [False]


@pytest.mark.asyncio
async def test_zero_busy_retries_restores_fail_on_first_refusal(monkeypatch):
    monkeypatch.setattr(utils, "PAGEINDEX_LLM_BUSY_RETRIES", 0)
    acompletion = AsyncMock(side_effect=_always_busy)
    with patch(ACOMPLETION, new=acompletion), patch(SLEEP, new=AsyncMock()) as sleep:
        with pytest.raises(litellm.ServiceUnavailableError):
            await _llm_completion(model="gpt-4o", prompt="hi")

    assert acompletion.await_count == 1
    assert sleep.await_count == 0


def test_the_busy_retry_count_is_env_overridable(monkeypatch):
    import importlib

    from agentic.knowledge import model_config

    assert model_config.PAGEINDEX_LLM_BUSY_RETRIES == 5
    monkeypatch.setenv("PAGEINDEX_LLM_BUSY_RETRIES", "2")
    try:
        assert importlib.reload(model_config).PAGEINDEX_LLM_BUSY_RETRIES == 2
    finally:
        monkeypatch.delenv("PAGEINDEX_LLM_BUSY_RETRIES", raising=False)
        importlib.reload(model_config)
