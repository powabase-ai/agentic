"""No provider key, no call: the providers agentic adds to litellm's
openai_like registry (Berget, Lyceum) never get a key litellm picked.

litellm sends every openai_like provider's request through one handler that
falls back to ``OPENAI_API_KEY`` when the provider's own key is missing, so a
``berget/`` or ``lyceum/`` call without ``BERGET_API_KEY`` / ``LYCEUM_API_KEY``
would carry the OpenAI key to a third party. ``api_key_kwargs`` resolves the
key itself and raises ``MissingProviderKeyError`` instead. Every HTTP request
is intercepted at ``httpx.Client.send`` / ``httpx.AsyncClient.send``. No
network.
"""

import ast
import json
from pathlib import Path
from unittest.mock import patch

import httpx
import litellm
import pytest

import agentic
from agentic import Agent
from agentic.agent import compaction
from agentic.execution.status import ExecutionStatus
from agentic.knowledge.indexing._pageindex_lib.utils import _llm_completion
from agentic.llm import MissingProviderKeyError
from agentic.llm.routing import api_key_kwargs
from agentic.llm.setup import OPENAI_LIKE_PROVIDER_KEY_ENVS, OPENAI_LIKE_PROVIDERS

OPENAI_KEY = "sk-openai-must-never-leave"
LITELLM_GLOBAL_KEY = "sk-litellm-global-must-never-leave"

# (model, the env var that holds its provider's key)
CASES = [
    ("berget/zai-org/GLM-5.3-Flash", "BERGET_API_KEY"),
    ("lyceum/z-ai/glm-5.3-flash", "LYCEUM_API_KEY"),
]
IDS = ["berget", "lyceum"]


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    """An OpenAI key (env and litellm globals) is available to litellm; the
    openai_like providers' own keys are not."""
    monkeypatch.setenv("OPENAI_API_KEY", OPENAI_KEY)
    monkeypatch.setattr(litellm, "api_key", LITELLM_GLOBAL_KEY)
    monkeypatch.setattr(litellm, "openai_key", LITELLM_GLOBAL_KEY)
    for env in OPENAI_LIKE_PROVIDER_KEY_ENVS.values():
        monkeypatch.delenv(env, raising=False)
    monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "true")


def _completion(model: str) -> dict:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": model.split("/", 1)[1],
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "hello"},
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


@pytest.fixture
def sent():
    """Every request litellm puts on the wire; each is answered with a chat
    completion (JSON), or an SSE stream when the request asks for one."""
    requests: list[httpx.Request] = []

    def send(self, request, *args, **kwargs):
        requests.append(request)
        body = json.loads(request.content or b"{}")
        model = "x/" + body.get("model", "m")
        if body.get("stream"):
            chunk = {
                "id": "chatcmpl-1",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": body.get("model", "m"),
                "choices": [
                    {"index": 0, "delta": {"content": "hello"}, "finish_reason": "stop"}
                ],
            }
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode(),
                request=request,
            )
        return httpx.Response(200, json=_completion(model), request=request)

    async def asend(self, request, *args, **kwargs):
        return send(self, request)

    with (
        patch.object(httpx.Client, "send", send),
        patch.object(httpx.AsyncClient, "send", asend),
    ):
        yield requests


def _assert_no_key_in(text: str) -> None:
    assert OPENAI_KEY not in text
    assert LITELLM_GLOBAL_KEY not in text


def _assert_refused(error: BaseException, model: str, env: str) -> None:
    assert isinstance(error, MissingProviderKeyError)
    assert error.env_var == env
    assert error.model == model
    assert error.provider == model.split("/", 1)[0]
    assert env in str(error)
    assert "no api_key was passed" in str(error)
    _assert_no_key_in(str(error))
    _assert_no_key_in(repr(error))


# ===== The resolver =====


def test_every_openai_like_provider_has_a_key_env():
    assert set(OPENAI_LIKE_PROVIDER_KEY_ENVS) == OPENAI_LIKE_PROVIDERS
    assert OPENAI_LIKE_PROVIDER_KEY_ENVS == {
        "berget": "BERGET_API_KEY",
        "lyceum": "LYCEUM_API_KEY",
    }


def test_the_error_is_exported():
    assert agentic.llm.MissingProviderKeyError is MissingProviderKeyError
    assert issubclass(MissingProviderKeyError, ValueError)


@pytest.mark.parametrize(("model", "env"), CASES, ids=IDS)
@pytest.mark.parametrize(
    "env_value", [None, "", "   "], ids=["unset", "empty", "blank"]
)
@pytest.mark.parametrize("api_key", [None, "", "  "], ids=["none", "empty", "blank"])
def test_no_key_raises_naming_the_env_var(monkeypatch, model, env, env_value, api_key):
    if env_value is not None:
        monkeypatch.setenv(env, env_value)

    with pytest.raises(MissingProviderKeyError) as raised:
        api_key_kwargs(model, api_key)

    _assert_refused(raised.value, model, env)


@pytest.mark.parametrize(("model", "env"), CASES, ids=IDS)
def test_the_env_key_is_passed_explicitly(monkeypatch, model, env):
    """Passed as api_key=, so litellm never resolves a key on its own."""
    monkeypatch.setenv(env, "pk-env")

    assert api_key_kwargs(model, None) == {"api_key": "pk-env"}
    assert api_key_kwargs(model, "") == {"api_key": "pk-env"}


@pytest.mark.parametrize(("model", "env"), CASES, ids=IDS)
def test_an_explicit_key_wins(monkeypatch, model, env):
    monkeypatch.setenv(env, "pk-env")

    assert api_key_kwargs(model, "pk-byok") == {"api_key": "pk-byok"}


@pytest.mark.parametrize(
    "model",
    ["gpt-4o", "openai/gpt-4o", "anthropic/claude-sonnet-4-5", "openrouter/x/y"],
)
def test_other_providers_are_unchanged(model):
    """litellm resolves their keys as before: nothing is added, an explicit
    key is passed through as given."""
    assert api_key_kwargs(model, None) == {}
    assert api_key_kwargs(model, "k") == {"api_key": "k"}
    assert api_key_kwargs(model, "") == {"api_key": ""}


# ===== Nothing is sent, on every path =====


@pytest.mark.parametrize(("model", "env"), CASES, ids=IDS)
@pytest.mark.parametrize("streaming", [True, False], ids=["stream", "no-stream"])
def test_agent_run_sends_nothing(monkeypatch, sent, model, env, streaming):
    monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", str(streaming).lower())

    output = Agent(model=model, system_prompt="test").run("hi")

    assert sent == []
    assert output.status == ExecutionStatus.FAILED
    assert env in output.error
    _assert_no_key_in(output.error)


@pytest.mark.parametrize(("model", "env"), CASES, ids=IDS)
def test_agent_stream_sends_nothing(sent, model, env):
    stream = Agent(model=model, system_prompt="test").stream("hi")
    chunks = []
    while True:
        try:
            chunks.append(next(stream))
        except StopIteration as stop:
            output = stop.value
            break

    assert sent == []
    assert chunks == []
    assert output.status == ExecutionStatus.FAILED
    assert env in output.error
    _assert_no_key_in(output.error)


@pytest.mark.asyncio
@pytest.mark.parametrize(("model", "env"), CASES, ids=IDS)
async def test_agent_arun_sends_nothing(sent, model, env):
    output = await Agent(model=model, system_prompt="test").arun("hi")

    assert sent == []
    assert output.status == ExecutionStatus.FAILED
    assert env in output.error
    _assert_no_key_in(output.error)


@pytest.mark.asyncio
@pytest.mark.parametrize(("model", "env"), CASES, ids=IDS)
async def test_agent_astream_sends_nothing(sent, model, env):
    with pytest.raises(MissingProviderKeyError) as raised:
        async for _ in Agent(model=model, system_prompt="test").astream("hi"):
            pass

    assert sent == []
    _assert_refused(raised.value, model, env)


@pytest.mark.parametrize(("model", "env"), CASES, ids=IDS)
def test_compaction_sends_nothing(sent, model, env):
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
        {"role": "user", "content": "c"},
    ]

    assert compaction.compact_messages(messages, model) is messages
    assert sent == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("model", "env"), CASES, ids=IDS)
async def test_indexing_sends_nothing(sent, model, env):
    with pytest.raises(MissingProviderKeyError) as raised:
        await _llm_completion(model, "hi")

    assert sent == []
    _assert_refused(raised.value, model, env)


@pytest.mark.parametrize(("model", "env"), CASES, ids=IDS)
def test_with_the_provider_key_the_request_carries_it(monkeypatch, sent, model, env):
    """The control: with the provider's key set, the same run goes out, with
    that key and not the OpenAI one."""
    monkeypatch.setenv(env, "pk-provider")

    output = Agent(model=model, system_prompt="test").run("hi")

    assert output.status == ExecutionStatus.COMPLETED, output.error
    assert [r.headers["authorization"] for r in sent] == ["Bearer pk-provider"]


# ===== Every call site uses the resolver =====


_SRC = Path(agentic.__file__).parent


def _litellm_calls() -> list[tuple[str, int, ast.Call]]:
    calls = []
    for path in sorted(_SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("completion", "acompletion")
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "litellm"
            ):
                calls.append((str(path.relative_to(_SRC)), node.lineno, node))
    return calls


def _passes_api_key_kwargs(call: ast.Call) -> bool:
    return any(
        keyword.arg is None
        and isinstance(keyword.value, ast.Call)
        and isinstance(keyword.value.func, ast.Name)
        and keyword.value.func.id == "api_key_kwargs"
        for keyword in call.keywords
    )


def test_every_litellm_completion_call_resolves_the_key_itself():
    """A new litellm.completion / acompletion call in agentic must spread
    ``**api_key_kwargs(model, api_key)`` into its arguments, or it could send
    an openai_like provider's request with a key litellm chose."""
    calls = _litellm_calls()
    assert len(calls) >= 11  # the call sites as of this test; a drop means a miss

    missing = [
        f"{path}:{line}"
        for path, line, call in calls
        if not _passes_api_key_kwargs(call)
    ]
    assert missing == []
