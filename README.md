# agentic

The agent/knowledge/orchestration/workflow engine that powers the [Powabase](https://github.com/powabase-ai/powabase) stack — a well-documented Python library you can also import on its own.

[![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-blue)](LICENSING.md)

## Features

- **Agent**: Single LLM-powered agent with a clean run() interface
- **Session Management**: Built-in conversation history tracking
- **Multi-Model Support**: Uses [litellm](https://github.com/BerriAI/litellm) for 100+ LLM providers
- **Type-Safe**: Full type hints and dataclass-based outputs
- **Orchestration**: Multi-agent coordination (sequential, supervisor, router, parallel)
- **Workflow**: Multi-step pipelines with conditional logic, loops, and a code-execution block (off by default; runs in-process, not sandboxed)

## Installation

Published on PyPI as **`powabase-agentic`**; the import module is **`agentic`**
(same split as `scikit-learn` → `import sklearn`).

```bash
# Using pip
pip install powabase-agentic

# Using uv
uv add powabase-agentic

# From source
git clone https://github.com/powabase-ai/agentic.git
cd agentic
pip install -e .
```

Optional extras: `pip install "powabase-agentic[rerankers]"` adds local
cross-encoder reranking models.

## Quick Start

```python
from agentic import Agent

# Create an agent
agent = Agent(
    model="gpt-4o-mini",
    system_prompt="You are a helpful assistant.",
)

# Run the agent
output = agent.run("What is 2+2?")
print(output.content)  # "2 + 2 equals 4."

# Check execution details
print(output.status)  # ExecutionStatus.COMPLETED
print(output.usage)   # {"prompt_tokens": 15, "completion_tokens": 8, ...}
```

## Multi-Turn Conversations

Use `AgentSession` to maintain conversation history:

```python
from agentic import Agent, AgentSession

agent = Agent(
    model="gpt-4o-mini",
    system_prompt="You are a helpful assistant.",
)

# Create a session
session = AgentSession()

# First turn
output1 = agent.run("My name is Alice", session=session)
session.add_output(output1)

# Second turn - agent remembers the name
output2 = agent.run("What's my name?", session=session)
session.add_output(output2)
print(output2.content)  # "Your name is Alice."

# Get conversation history
messages = session.get_messages()
```

## Async Support

```python
import asyncio
from agentic import Agent

async def main():
    agent = Agent(model="gpt-4o-mini", system_prompt="You are helpful.")
    output = await agent.arun("Hello!")
    print(output.content)

asyncio.run(main())
```

## Model Selection

agentic uses [litellm](https://github.com/BerriAI/litellm) under the hood, supporting 100+ LLM providers:

```python
# OpenAI
agent = Agent(model="gpt-4o")

# Anthropic
agent = Agent(model="claude-3-opus-20240229")

# Azure OpenAI
agent = Agent(model="azure/my-deployment")

# Local models (Ollama)
agent = Agent(model="ollama/llama2")

# Berget AI (EU-hosted open-weight models; agentic registers the provider)
agent = Agent(model="berget/moonshotai/Kimi-K3.1-Pro")

# Lyceum (open-weight models; agentic registers the provider)
agent = Agent(model="lyceum/moonshotai/kimi-k3.1-pro")
```

Set up API keys via environment variables:
```bash
export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."
export BERGET_API_KEY="..."  # optional BERGET_API_BASE overrides https://api.berget.ai/v1
export LYCEUM_API_KEY="..."  # optional LYCEUM_API_BASE overrides https://api.lyceum.technology/openai/v1
```

agentic adds the `berget` and `lyceum` providers to litellm's openai_like provider registry on import. If a litellm upgrade moves that registry, `agentic.llm.setup.BERGET_PROVIDER_REGISTERED` and `LYCEUM_PROVIDER_REGISTERED` are `False`, a warning is logged, and agentic adds no `berget/` or `lyceum/` models to litellm's model map.

A `berget/` or `lyceum/` call with no `api_key` and no `BERGET_API_KEY` / `LYCEUM_API_KEY` raises `agentic.llm.MissingProviderKeyError` before anything is sent: left to itself, litellm would send `OPENAI_API_KEY` to that provider. Code that calls litellm directly for these models should pass the key itself; `agentic.llm.routing.api_key_kwargs(model, api_key)` returns the argument to spread into the call.

A host whose caller brings its own provider key for one run opens `agentic.llm.provider_keys_scope({"openai": key, ...})` around that run. Inside it, every model call agentic makes to a covered provider is sent with the scope's key: the agent loop (`run`, `arun`, `stream`, `astream`) and its fallback model, compaction, delegated, supervising and merging agents, tree search, `LiteLLMEmbedder` and `LiteLLMReranker`. A key passed as `api_key` (or in an embedder's or reranker's `provider_params`) does not override it, and nothing falls back to another key for that provider: a key the provider rejects fails the call, the run does not move to its fallback model, tree search inside a scope fails instead of answering from all documents, and a tool whose model call is rejected on the scope's key fails the run instead of returning an error result to the model. Only rejections of calls the scope covers do that (`agentic.llm.provider_keys.is_caller_key_rejection`): another provider's rejected key, or an error naming no provider (a custom tool's 403), keeps its usual handling. An embedder or reranker with its own `api_base` keeps its own key, since the scope's key is never sent to another address. Providers the scope does not name keep their usual key; with `refuse_uncovered_fallback=True` an agent on a covered model does not move to a fallback model of an uncovered provider. Provider names are litellm's (plus `berget`, `lyceum` and `google`); unknown names, names repeated in another case, and keys outside 20 to 1024 printable characters, or without both letters and digits, are refused. `google` covers `gemini`; `openai` covers `text-completion-openai`; `mistral` covers `codestral`. Vertex AI authenticates with the host's Google Cloud credentials, not an API key, so in a scope that names `google` or `gemini` a `vertex_ai` or `vertex_ai_beta` model (including a bare `gemini-*` name, which litellm routes to Vertex) raises `ProviderKeyScopeError` before anything is sent. The scope is a `ContextVar`: it follows the run into asyncio tasks and threads started with `contextvars.copy_context().run`; `stream()` and `astream()` keep the scope open when they are called for their whole iteration, also when consumed after the block has closed. Such a stream runs in a copy of the context taken when `stream()` / `astream()` was called: context variables set later are not seen by it, and what it sets is not visible to the caller. A copied context that outlives its scope keeps no keys: a call there to a provider the scope covered raises `ProviderKeyScopeError` rather than use another key. The keys stay in memory (`ProviderKeys` is immutable, has no key in its repr and refuses to be pickled). `redact()` replaces the current scope's keys with `[REDACTED]` in run errors, error events and tool results (text parts of multimodal results and hook-edited results too); other runs' keys never touch this run's text. After `agentic.llm.provider_keys.install_log_redaction()`, log records are redacted with the keys of every scope open in the process: message, args, tracebacks (a redacted `exc_text` replaces `exc_info`), `stack_info` and `extra` fields (strings, and strings in lists, tuples and dicts; other objects in `extra` are logged as they are), once per record; output printed outside logging is not. A host's own litellm calls ask `agentic.llm.provider_keys.scoped_key_for_model(model)`.

The Lyceum models are `lyceum/moonshotai/kimi-k3.1-pro`, `lyceum/z-ai/glm-5.3` (text only, no image input) and `lyceum/z-ai/glm-5.3-flash`. Kimi K3.1 Pro on Lyceum rejects the `reasoning_effort` values `minimal` and `xhigh`, so agentic sends `low` and `max` for them.

On an agent run's last step (`max_steps`, or the token budget spent) the model may not call a tool. Where the provider accepts `tool_choice: "none"` (Anthropic, OpenAI, Azure, OpenRouter, Gemini, Mistral, Berget, Lyceum), the tools stay in the request and their use is forbidden; elsewhere they are left out. If the model still calls a tool there, the call is not stored: the loop ends without running it, and a stored call with no result would be refused when the next turn replays the history.

When an agent run makes the same tool call (same tool, same raw arguments) 3 times in a row, the run is not failed. The first time, a notice is appended to that call's result telling the model that repeating it will not change the result and to change the arguments or answer with what it has, and a `doom_loop_warning` event is emitted (`execution_id`, `tool_name`, `step`, `repeats`, `detection`, `forced_final_answer`; a sub-agent shares its parent's `on_event`, so `execution_id` says which run warned). The count then starts over. The second time in the same run, the next step is the final answer step, the same as the `max_steps` last step, and the notice tells the model that tool use is disabled for the rest of this response. A run that has had a warning and ends without an answer (nothing, whitespace only, or withheld tool-call markup) fails with an error starting "Doom loop detected: 3 identical tool calls in a row": the final step forced by the second detection, but also the `max_steps` or token-budget last step that ends a run before a second detection can (with `max_steps` of 4 to 6), or a step that answers nothing. The notice is in the message history (what the model is sent, and `AgentOutput.messages`) only: the `ToolCallRecord`, the `tool_result` event and PostToolUse hooks see the tool's own result.

Before a tool runs, its arguments are checked against its `input_schema` (`agentic.agent.tools.check_arguments`). The check runs after PreToolUse hooks, on the arguments the tool will receive, so a key a hook fills in counts. One consequence of that order: an approval hook can ask a person to approve a call that the check then refuses (the tool does not run). A tool's own `validate_input` override still runs first. Three kinds of call get a tool error, naming the valid parameters when the schema lists `properties`, and the tool is not run: a call that leaves out a key listed in `required`; a call that has keys but none of them in `properties`; and, when the schema's `required` list is not empty, a call whose arguments are not valid JSON (an all-optional tool runs with `{}` as before; on the streamed path arguments that do not parse end the stream as truncated before the check is reached). A call with at least one known key runs as before, extra keys included, also when the schema has `additionalProperties: false`, because many servers that publish it drop unknown keys rather than refuse them. A schema with no `properties` is checked only for `required`. So is one that allows extra keys explicitly or uses a keyword that can admit keys not listed in `properties`: `additionalProperties` set to `true` or a schema, `patternProperties`, `anyOf`/`oneOf`/`allOf`, `$ref`, `if`, `dependencies`, `dependentSchemas` or `unevaluatedProperties`. A schema that lists every key in `required` (as strict-mode schemas do) gets every call without one of them refused, even when the tool's handler would accept it. Set `AGENT_TOOL_ARGUMENT_CHECK` to `false`, `0`, `off` or `no` (any case) to turn the check off; it is on by default.

A final answer is checked for chat-template markup the provider should have consumed (`agentic.llm.clean_final_answer`, public so a host can apply the same rule), on every entry point: `run()`, `arun()`, `stream()` and `astream()`. End-of-turn tokens it ends with (`<|im_end|>`, `<|end|>`, `<|eot_id|>`, ...) are stripped and the answer kept. An answer in which tool-call markup starts the text or a line (after optional spaces, outside a fenced code block) is withheld: that is a tool call the model wrote as text (Kimi's `<|tool_call_begin|>` or `<|open|>…<|sep|>`, Llama's `<|python_tag|>`, a gpt-oss header addressed `to=` a tool, GLM's `<tool_call>…<arg_key>`, Mistral's `[TOOL_CALLS]`, DeepSeek's `<｜tool▁calls▁begin｜>`, ...). A complete Kimi call counts anywhere outside a code span or fenced block, also right after prose on the same line: a call section (`<|tool_calls_section_begin|>` then `<|tool_call_begin|>`) or `<|open|>name<|sep|>`. The run completes without content, as with an empty answer, the stored message holds the same, and a `final_answer_withheld` event is emitted on the context. Markup anywhere else ships as written, so an answer can quote it: a single token after text on the same line, or anything in a code span or a fenced code block. So does any other token, such as `<|endoftext|>` mentioned in prose. Streamed content (`content_delta` events in `run()`, the chunks and `on_content_delta` of `stream()`, the chunks of `astream()`) follows the same rule as it arrives: a trailing end-of-turn token or tool-call markup is never streamed, so without markup the streamed text equals the returned answer. A line that may still become markup is held until it is resolved; `<tool_call>`, `<|open|>` and a gpt-oss header for at most 256 characters, after which they are prose. Text before tool-call markup may already have been streamed; a host withdraws it on `final_answer_withheld`.

`Agent(parallel_tool_calls=False)` asks the model for at most one tool call per step (`True` allows several); it is sent on every step that offers tools the model may call. Left at `None`, nothing is sent and the provider's default applies. It is not sent, and a `parallel_tool_calls_not_sent` warning is logged once per model, to a model litellm does not list the parameter for (`agentic.llm.routing.supports_parallel_tool_calls`; the OpenAI o-series, Ollama and Cohere, which litellm would refuse, and the o-series on Azure), or on a run with `response_format` (on some Claude models litellm forces the format through a tool choice that the parameter would replace). litellm drops it for Gemini and Bedrock, so there it has no effect.

Streaming agent model calls time out after `AGENT_LLM_TIMEOUT_SECONDS` (default `300`) without a response. On a stream this bounds the wait for each chunk, not the length of the answer, and it applies per attempt, so litellm's retries still run. `0` or less uses litellm's own default (6000s). Non-streaming calls always use litellm's default, since a timeout there would cap the whole generation.

A tool result that mixes text and images (a list of `text` and `image_url` parts) is split, because a `tool` message must be a string. The `tool` message holds every text part, in order, and a numbered marker where each image was, `[image 1]`, `[image 2]`, ... counted per tool call. When the text right before an image is a label, ending in `:`, the marker goes on its line (`PDF page 3: [image 1]`); otherwise it goes on its own line, so a sentence such as an error about another page is not read as naming the image. The images follow, after all of the step's `tool` messages, in one `user` message per call. That message holds only text the library writes: a lead line, `Images from tool call <id> (<tool name>):` with the id the `tool` message's `tool_call_id` carries, and the marker directly before each image. No text the tool returned goes into it, since tool output (a document's text, say) must not read as the user's own words. When the image limits below replace an image, the replacement text takes its place and the marker stays.

Inline (base64 data URL) images in an agent's request are capped at `AGENT_MAX_INLINE_IMAGE_BYTES` (default `20000000`), so a run whose tools return many images stays under the provider's maximum request size. Over the cap, images in the request are swapped for a short text note, the oldest turn's first, and within a message its last image first (a search returns its best match first), so a result keeps its best pages, and an image once trimmed stays out on later steps unless the room grows (after a summary, say). Every removed image gets the same note, which also asks the model to narrow the search, so a message reads the same from step to step. The system message, the run's question and the newest turn (every message holding images from the step's tool calls) are left alone by the cap. `0` or less turns the cap off. Request size limits differ by provider and platform (from 20 MB to over 100 MB); set the cap below the limit of the one you use. For a provider with a known lower limit (`agentic.llm.setup.PROVIDER_MAX_REQUEST_BYTES`: Lyceum, 15 MB; add or change one with `AGENT_PROVIDER_MAX_REQUEST_BYTES`, e.g. `bedrock=19000000,lyceum=15000000`, `0` to remove one), the images are also kept within what that limit leaves once the rest of the request is counted. That limit is the provider's, not a budget, so it applies to the newest turn and the run's question too: when their images alone are over it, the newest turn's images are trimmed from the end of each result, then the question's. Only the system message is never changed.

`AGENT_MAX_IMAGES_PER_REQUEST` caps the number of images in a request the same way, oldest removed first. It is off by default (`0`). Unlike the byte cap it counts remote image URLs too, because providers count them.

If the provider still refuses a request for its size in bytes, the run sends it again once with half the inline image bytes and keeps that tighter cap for the rest of the run. If the provider refuses it because an image is over the limit that applies to requests with many images, the run sends it again once with fewer images: at most 20, or half the number sent when 20 or fewer were sent. Only when that does not help does the run summarize or truncate the conversation. The halved byte cap counts as the provider's limit, so the retry trims the newest turn's images too when they alone are over it; images in the system message are never removed.

For the context-window budget, an agent run counts everything it has already sent as the provider reported it (`prompt_tokens` plus the reply's `completion_tokens`) and estimates only what was appended since. When a message that was sent is changed in place afterwards (an old tool result pruned, an image swapped for the note), the reported count is kept and adjusted by the estimated difference. After a summary, after a truncation that dropped messages, after a switch to another model, and when the provider reports no usage, the run falls back to its own estimate until the next call reports usage. An image not yet sent is estimated from its pixel dimensions, read from the data URL's header (about width × height / 750 tokens, bounded at 85 and 4,784), and never from its encoded size; when the dimensions cannot be read it counts 1,600.

Requests to URLs a user configures (a `CustomTool` endpoint, an HTTP hook, an MCP server, a workflow API call block, a reranker's `api_base`) reach public addresses only. The host is resolved once, every address it resolves to must be public, and the connection goes to a checked address without a second lookup; for https the certificate is still verified against the host name. Redirects are followed by agentic, not by requests, at most 5, and each one is checked the same way. The API call block and a reranker's `api_base` never follow a redirect: the API call block returns it to the workflow. Not public: private, loopback, link-local, shared (`100.64.0.0/10`), multicast, reserved, documentation and unspecified addresses, Azure's platform address `168.63.129.16`, and IPv6 addresses that carry one of them (IPv4-mapped, NAT64; 6to4 and Teredo are always refused). A URL that other HTTP clients could read differently is refused too: one with a backslash, a control character or whitespace, or whose host as `urllib.parse.urlsplit` reads it is not the host that is checked.

Every refused URL gets the same message, whatever the reason (an internal address, a host that does not resolve, a malformed URL): `This URL can't be reached: its host does not resolve to a public address.` (`agentic.outbound.REFUSED_URL_MESSAGE`). So a user cannot tell an internal host name from a typo. A custom tool returns `Error: ` and that message to the model. The reason is logged once per refusal at WARNING by `agentic.outbound`, with the host, the redirect hop and the caller (tool name, hook id and event); it can name the internal address the host resolved to, and it never includes the path or query. An HTTP hook on an event that can block (`OnRunStart`, `PreToolUse`, `OnDelegation`, `PreResponse`) denies when its URL is refused, with the message `Hook URL blocked: ` and the message above. A hook on `PostToolUse` or `OnRunComplete` fails open, and so does any other HTTP failure of a hook.

Proxy environment variables (`HTTP_PROXY`, `HTTPS_PROXY`) and netrc are not used for these requests, because a proxy would resolve the host itself; `REQUESTS_CA_BUNDLE` and `CURL_CA_BUNDLE` still are. On a redirect, `Cookie` and `Proxy-Authorization` headers are dropped, and `Authorization` too when the redirect goes to another host. Other headers (an `X-API-Key`, say) do go to the next host, as with requests. The API call block's timeout bounds the whole request, body included, and is capped at 300 seconds; its response body is capped at 10 MiB.

A host application can make its own requests the same way: `agentic.outbound.safe_request(method, url, **requests_kwargs)` takes the arguments of `requests.request` and returns a `requests.Response` (plus `total_timeout`, `max_body_bytes` and `log_label`); `agentic.outbound.pinned_httpx_client(url)` returns an `httpx.Client` that sends only to the checked address of `url`, for a library that takes its own client; and `agentic.outbound.check_url(url)` only checks. They raise `agentic.outbound.SSRFError` (a `ValueError`; `reason` holds the reason, for logs). `check_url` alone does not protect a request made later with another client: the host can resolve differently by then, or redirect.

These calls are not checked by agentic, so a host must not let users set them, or must check them itself: an embedder's `api_base` (`LiteLLMEmbedder` hands it to litellm, which follows redirects), and the `*_base_url` endpoints the document extractors read from `provider_keys` (`paddleocr_base_url`, `lighton_base_url`, `llamaparse_base_url`), which they call with plain requests. Take those from the environment, or strip them from a user's `provider_keys`.

A model name that contains `://` is refused before it reaches litellm (`agentic.outbound.UnsafeModelIdentifierError`, a `ValueError`; `check_model_identifier(model)` checks one): litellm uses names such as `huggingface/http://host/...` as the endpoint to call. This applies to agent and other completion calls, `LiteLLMEmbedder` and `LiteLLMReranker`.

`LiteLLMReranker` takes an `api_base` only for the providers whose litellm rerank call can use the pinned client (`agentic.knowledge.reranker.litellm.PINNABLE_RERANK_PROVIDERS`: `azure_ai`, `cohere`, `dashscope`, `deepinfra`, `fireworks_ai`, `hosted_vllm`, `huggingface`, `infinity`, `jina_ai`, `litellm_proxy`, `nvidia_nim`, `voyage`). With any other provider (`together_ai`, `bedrock`, ...) an `api_base` raises `ValueError`.

A self-hosted deployment that calls its own internal services on purpose lists them in `AGENTIC_OUTBOUND_ALLOW`, comma-separated: networks or addresses (`10.20.0.0/16`, `192.168.1.5`, `fd00::/8`), whose addresses are then allowed, and exact host names (`tools.internal.example`), allowed whatever they resolve to (no wildcards; a sub-domain is not included). Entries take no scheme and no port. The list applies to the whole process (every user of the deployment) and to redirect targets too. It is read on every request and is empty by default, so nothing private is allowed. An entry that is not a valid network (a network with bits set after its prefix, such as `10.0.0.5/24`, is not) and not a plain host name is ignored with a warning, logged once per value; `0.0.0.0/0` and `::/0` are kept but warned about, since they turn the check off.

Uploaded docx and pptx files are converted to PDF with LibreOffice. Before that, every external relationship (a linked image, template or sub-document, a hyperlink target) is removed from the file, and LibreOffice runs with its proxy settings pointed at a closed local port, so the conversion fetches nothing a document names. A file that is not a zip package is refused. Where you can, also run the converter without network access.

Workflow code blocks (block type `code`, and its old name `function`) are off unless the operator sets `AGENTIC_CODE_BLOCKS_ENABLED` to `1`, `true`, `yes` or `on` (any case); unset or any other value leaves them off. It is read on every run and applies to the whole process. While they are off, a code block raises `agentic.workflow.blocks.CodeBlocksDisabledError` (a `RuntimeError`, with a message saying that code blocks are disabled on this deployment): the workflow reports a block error and nothing after that block runs. An empty code block fails the same way. A code block runs its Python inside the process that runs the workflow, with `exec()`. Its restrictions (a reduced set of builtins, a check for dunder names, and an import list only for old workflows that set `imports`) are not a security boundary. Without an `imports` setting the code can import any installed module, so it can run commands, read and write files, read the process's environment (including any keys in it) and reach whatever network the process can, all as the process user. Enable code blocks only where everyone who can write a workflow is trusted with that process, or where the process itself runs in an isolated sandbox. A host application can ask with `agentic.workflow.blocks.code_blocks_enabled()`.

## Upgrade notes

### 0.14.0

These changes can break an existing setup:

- **Workflow code blocks are off by default.** Set `AGENTIC_CODE_BLOCKS_ENABLED=true` to keep running them (only where the code is trusted, see above). While they are off a code block fails the workflow at that block.
- **Internal URLs are refused.** Custom tools, HTTP hooks, MCP servers, workflow API call blocks and a reranker's `api_base` can no longer reach private, loopback, link-local or other non-public addresses, directly or through a redirect or DNS. List internal services you call on purpose in `AGENTIC_OUTBOUND_ALLOW`.
- **These calls ignore `HTTP_PROXY` / `HTTPS_PROXY`.** A deployment that can reach the internet only through a proxy can no longer reach custom tool, hook or MCP URLs.
- **An HTTP hook on a blocking event denies when its URL is refused** (an internal host, a host that does not resolve). Before, the action went ahead. Hooks on `PostToolUse` and `OnRunComplete` still fail open.
- **One message for every refused URL**, `agentic.outbound.REFUSED_URL_MESSAGE`. A custom tool now returns `Error: ` and that message instead of `Error: URL blocked — ...`. Code that matched the old texts (`URL targets an internal or non-public address`, `Could not resolve the URL's host`) should check for `SSRFError` instead; the reason is in `SSRFError.reason` and the log.
- **A URL with a backslash, a control character or whitespace is refused**, even if requests would have sent it.
- **A model name containing `://` is refused** (`UnsafeModelIdentifierError`).
- **`LiteLLMReranker` refuses an `api_base`** for a provider outside `PINNABLE_RERANK_PROVIDERS`, and never follows a redirect from one.
- **docx and pptx conversion drops external links** and refuses a file that is not a zip package.
- **API call block:** its timeout now bounds the whole request and is capped at 300 seconds; a response body over 10 MiB is an error.
- **Platform API block:** a `resource_id` or `db_row_id` is sent as one quoted path segment; `.` and `..` are refused.
- New dependencies: `urllib3` and `httpcore` are declared (they were already installed with requests and httpx).

## Core Concepts

### Agent

An `Agent` wraps an LLM with a system prompt. It provides a simple `run()` method that handles message formatting, LLM calls, and response parsing.

### AgentOutput

The result of `agent.run()`. Contains:
- `content`: The LLM's response text
- `status`: Execution status (COMPLETED, FAILED, etc.)
- `messages`: All messages exchanged
- `usage`: Token usage statistics
- Timing information (`started_at`, `completed_at`)

### AgentSession

Container for conversation history. Pass a session to `run()` to include previous messages in the context.

### ExecutionContext

Runtime context carrying `execution_id`, `session_id`, and custom metadata. Created automatically or can be provided explicitly.

Set `on_event` to receive a run's events as dicts. Every context of an orchestration shares that one callback, so the supervisor's and every delegated agent's events arrive on one stream, and each event says who emitted it:

| Key | On | Meaning |
|---|---|---|
| `execution_id` | every event | The `execution_id` of the context that emitted it. |
| `depth` | every event | `0` for the run the host started, `1` for an agent it delegated to, `2` for that agent's own delegate, and so on. |
| `agent_name` | a delegated agent's events | The name of the agent that emitted it. Absent on the top-level run's events. |
| `agent_id` | a delegated agent's events | The host's id for that agent. Absent on the top-level run's events, and when the agent was registered without an id. |

These four keys always describe the emitter. `delegation_started` and `delegation_completed` are emitted by the run that delegates, so they carry that run's stamp, and name the delegate with keys of their own: `agent` (its name), `child_agent_id` (its id, `null` when it has none) and `child_execution_id` (the `execution_id` on the delegate's events). No event of the library sets a stamped key itself. An event your own tool emits with one of them already set keeps your value, so use other key names for anything that is not the emitter.

`context.child_context(agent_name=..., agent_id=...)` creates the context of a sub-agent run: one level deeper, with the same `on_event`. The two optional arguments name the agent it runs and are what its events carry. `DelegateTool` and the sequential and parallel strategies pass the agent's name and the id it was registered with (`DelegateTool(agent_id=...)`, `Orchestration.add_entity(..., agent_id=...)`); the parallel strategy's merge step runs in the orchestration's own context, so its events are top-level. A child shares its parent's `abort_signal`; `child_context(own_abort_signal=True)` gives it a signal of its own that is also set when the parent's is, so aborting the parent still stops the child and aborting the child stops nothing else.

An orchestration can run an agent with `Agent.run()` keyword arguments of its own: `Orchestration.add_entity(..., run_options={"fallback_model": "gpt-4o", "timeout_seconds": 30})`, or `DelegateTool(run_options=...)`. The supervisor, sequential and parallel strategies all pass them. `input`, `session`, `context`, `tools` and `max_steps` are set by the orchestration and cannot be given; one of them, or a key the agent's `run()` does not accept (such as `temperature`, which is an `Agent` setting), raises `ValueError` where the options are set. A `timeout_seconds` ends that agent's run only, never the run that delegated or the agents beside it: a supervisor gets the delegate's result and carries on, a sequential run fails at that step, and a parallel run lets the other agents finish and then fails naming the agent that timed out.

`content_delta` and `reasoning_delta` events also carry the `step` they belong to.

See [docs/CONCEPTS.md](docs/CONCEPTS.md) for detailed documentation.

## Project Structure

```
agentic/src/agentic/
├── agent/           # Agent implementation
│   ├── agent.py     # Agent class
│   ├── output.py    # AgentOutput dataclass
│   └── session.py   # AgentSession for history
├── orchestration/   # Multi-agent coordination (sequential, supervisor, router, parallel)
├── workflow/        # Pipeline execution (blocks, conditions, code blocks)
└── execution/       # Shared infrastructure
    ├── context.py   # ExecutionContext
    ├── status.py    # ExecutionStatus enum
    └── base.py      # BaseOutput class
```

## Development

```bash
# Install with dev dependencies
pip install -e ".[dev]"

# Run tests
pytest

# Type checking
mypy src/agentic
```

## License

Source-available under [PolyForm Noncommercial 1.0.0](LICENSE); commercial use
requires an enterprise agreement — see [LICENSING.md](LICENSING.md). Free for
government, research, education, charity, and personal noncommercial use.
Releases up to and including v0.6.2 remain available under Apache-2.0.

## Contributing

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md), including
the [licensing of contributions](CONTRIBUTING.md#licensing-of-contributions), and
submit a pull request.

