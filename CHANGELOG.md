# Changelog

## [0.14.0](https://github.com/powabase-ai/agentic/compare/v0.13.1...v0.14.0) (2026-12-29)


### ⚠ BREAKING CHANGES

* URLs that resolve to internal or non-public addresses are refused (allow them with AGENTIC_OUTBOUND_ALLOW); workflow code blocks fail unless AGENTIC_CODE_BLOCKS_ENABLED=true; a blocking HTTP hook whose URL is refused denies the action; every refusal shows one message. See "Upgrade notes" in the README.

### Features

* check every request to a user-configured URL against the addresses its host resolves to; code blocks off by default ([#75](https://github.com/powabase-ai/agentic/issues/75)) ([01dc1e4](https://github.com/powabase-ai/agentic/commit/01dc1e4a962f6eedb028115fc0299e7ddcc39568))

## [0.13.1](https://github.com/powabase-ai/agentic/compare/v0.13.0...v0.13.1) (2026-12-22)


### Bug Fixes

* **deps:** cap litellm below 1.109 ([#73](https://github.com/powabase-ai/agentic/issues/73)) ([5909e89](https://github.com/powabase-ai/agentic/commit/5909e896533e8d4c4c1c6515e47af623ed18e98f))

## [0.13.0](https://github.com/powabase-ai/agentic/compare/v0.12.1...v0.13.0) (2026-12-22)


### Features

* **llm:** per-run provider keys scope ([#71](https://github.com/powabase-ai/agentic/issues/71)) ([e649bd4](https://github.com/powabase-ai/agentic/commit/e649bd46c48447aed69e98f0bdd38c647f7bdd31))

## [0.12.1](https://github.com/powabase-ai/agentic/compare/v0.12.0...v0.12.1) (2026-12-16)


### Bug Fixes

* names of OpenAI models shut down in Oct/Dec 2026 run their gpt-5.4 replacement; defaults move to gpt-5.4-mini ([#69](https://github.com/powabase-ai/agentic/issues/69)) ([b5163c7](https://github.com/powabase-ai/agentic/commit/b5163c7b35392965f019bd1d9e4fcabe2bb6c938))

## [0.12.0](https://github.com/powabase-ai/agentic/compare/v0.11.2...v0.12.0) (2026-12-13)


### Features

* delegated agents run with their own run options ([#67](https://github.com/powabase-ai/agentic/issues/67)) ([86e5547](https://github.com/powabase-ai/agentic/commit/86e5547b4a733f2743bcd704dac8979bcadc762b))
* events name the execution and delegated agent that emitted them ([#66](https://github.com/powabase-ai/agentic/issues/66)) ([fbfb455](https://github.com/powabase-ai/agentic/commit/fbfb455631cb9ffa10d4e9f7072dba15793ff7c4))

## [0.11.2](https://github.com/powabase-ai/agentic/compare/v0.11.1...v0.11.2) (2026-12-10)


### Bug Fixes

* wait and retry when the provider refuses a tree-building call as busy ([#64](https://github.com/powabase-ai/agentic/issues/64)) ([20cf33a](https://github.com/powabase-ai/agentic/commit/20cf33a47b992798353c9079ba3d96ffbf41d0e3))

## [0.11.1](https://github.com/powabase-ai/agentic/compare/v0.11.0...v0.11.1) (2026-12-08)


### Bug Fixes

* shed the newest tool result's images when they alone exceed a provider's request limit ([#62](https://github.com/powabase-ai/agentic/issues/62)) ([e59be8a](https://github.com/powabase-ai/agentic/commit/e59be8a5451817e80f3d559232fe846dfc9c1d31))

## [0.11.0](https://github.com/powabase-ai/agentic/compare/v0.10.0...v0.11.0) (2026-12-08)


### Features

* recover from repeated identical tool calls and check tool arguments against their schema ([#59](https://github.com/powabase-ai/agentic/issues/59)) ([2d36e80](https://github.com/powabase-ai/agentic/commit/2d36e80c7b8de535a49c10f1b98ffe99862f298c))


### Bug Fixes

* mark where each image was when a multimodal tool result is split ([#60](https://github.com/powabase-ai/agentic/issues/60)) ([6146ebf](https://github.com/powabase-ai/agentic/commit/6146ebf45f58ec9f36403edac19c178daf3083ce))

### ⚠ Behaviour change

* Three identical consecutive tool calls no longer fail a run at once. The model gets a notice; a run that then answers (or answers on a forced final step) completes, and a `doom_loop_warning` event is emitted. A run that still ends without an answer fails with the same `Doom loop detected` error, after up to 4 more LLM calls than before.
* Tool calls are checked against the tool's schema before the tool runs. Refused with a tool error: invalid JSON when the schema has `required` keys, a missing `required` key, or only keys unknown to `properties`. Strict-mode schemas that list every key in `required` therefore refuse calls that leave one out. `AGENT_TOOL_ARGUMENT_CHECK=false` restores the old behaviour.

## [0.10.0](https://github.com/powabase-ai/agentic/compare/v0.9.0...v0.10.0) (2026-12-07)


### Features

* add Lyceum as an LLM provider ([#57](https://github.com/powabase-ai/agentic/issues/57)) ([9dbdc43](https://github.com/powabase-ai/agentic/commit/9dbdc43cf99ad4d496dba5da21b0242dee38f01c))

### ⚠ Behaviour change

* An `Agent` with an explicit `api_key` no longer falls back to a `fallback_model` of another provider. The run fails with no request to the fallback, and `model_fallback_skipped` is logged. This also blocks openai→azure, anthropic→bedrock/vertex_ai, gemini→vertex_ai and fallbacks to keyless or IAM-authenticated providers (for example Ollama, Bedrock, Vertex AI). To keep a cross-provider fallback, leave `api_key` unset and set each provider's key in its environment variable.

## [0.9.0](https://github.com/powabase-ai/agentic/compare/v0.8.1...v0.9.0) (2026-12-06)


### Features

* count images by reported usage and pixel size, cap inline images per request, keep the task through compaction ([7b4cb5a](https://github.com/powabase-ai/agentic/commit/7b4cb5a67915432c5f204913df9363f3671aa4fe))

## [0.8.1](https://github.com/powabase-ai/agentic/compare/v0.8.0...v0.8.1) (2026-12-05)


### Bug Fixes

* run stream()'s worker thread in the caller's context ([#2](https://github.com/powabase-ai/agentic/issues/2)) ([dd63a30](https://github.com/powabase-ai/agentic/commit/dd63a301d1dfb0feaf85ea0d55fe7825066b7be7))

## [0.8.0](https://github.com/powabase-ai/agentic/compare/v0.7.0...v0.8.0) (2026-12-04)


### Features

* add Berget AI as an OpenAI-compatible LLM provider ([b5767c3](https://github.com/powabase-ai/agentic/commit/b5767c346e7aeef5cd1a3bca7576405a423fb855))

## [0.7.0](https://github.com/powabase-ai/agentic/compare/v0.6.2...v0.7.0) (2026-11-27)


### ⚠ BREAKING CHANGES

* relicense under PolyForm Noncommercial 1.0.0 ([#49](https://github.com/powabase-ai/agentic/issues/49))

### Features

* relicense under PolyForm Noncommercial 1.0.0 ([#49](https://github.com/powabase-ai/agentic/issues/49)) ([a0815fe](https://github.com/powabase-ai/agentic/commit/a0815fe2936ce47b9722ca0f14c5e633c7710281))

## [0.6.2](https://github.com/powabase-ai/agentic/compare/v0.6.1...v0.6.2) (2026-11-10)


### Bug Fixes

* **knowledge:** keep text after an unclosed code fence in MarkdownHeaderChunking ([#47](https://github.com/powabase-ai/agentic/issues/47)) ([8335843](https://github.com/powabase-ai/agentic/commit/8335843719bfc417aaa477af57cfa97f1826f846))

## [0.6.1](https://github.com/powabase-ai/agentic/compare/v0.6.0...v0.6.1) (2026-10-06)


### Bug Fixes

* **agent:** replay OpenRouter reasoning within a run ([#43](https://github.com/powabase-ai/agentic/issues/43)) ([2dd9053](https://github.com/powabase-ai/agentic/commit/2dd905361d4212fee6690a44ae775aa2bfdaf461))

## [0.6.0](https://github.com/powabase-ai/agentic/compare/v0.5.3...v0.6.0) (2026-10-02)


### Features

* support Claude 5.5, GPT-6 and Kimi K3 on litellm 1.103.2 ([#41](https://github.com/powabase-ai/agentic/issues/41)) ([3d0daab](https://github.com/powabase-ai/agentic/commit/3d0daab8f8a9b4deac0c73da448764474262078d))

## [0.5.3](https://github.com/powabase-ai/agentic/compare/v0.5.2...v0.5.3) (2026-09-24)


### Bug Fixes

* **agent:** bound streaming agent model calls with an explicit timeout ([#37](https://github.com/powabase-ai/agentic/issues/37)) ([268944a](https://github.com/powabase-ai/agentic/commit/268944a7665228e90fbb146c1fa9072e89eeb091))

## [0.5.2](https://github.com/powabase-ai/agentic/compare/v0.5.1...v0.5.2) (2026-09-23)


### Bug Fixes

* **llm:** register claude-opus-5-5 with litellm and request summarized thinking ([#35](https://github.com/powabase-ai/agentic/issues/35)) ([de3c5f9](https://github.com/powabase-ai/agentic/commit/de3c5f9a1702169828edba992a8069f23862d5f7))

## [0.5.1](https://github.com/powabase-ai/agentic/compare/v0.5.0...v0.5.1) (2026-09-23)


### Bug Fixes

* **agent:** replay provider reasoning within a run ([#33](https://github.com/powabase-ai/agentic/issues/33)) ([a854ec4](https://github.com/powabase-ai/agentic/commit/a854ec4272eee2fc85bd7f68bbb6195acb9dca05))

## [0.5.0](https://github.com/powabase-ai/agentic/compare/v0.4.0...v0.5.0) (2026-09-21)


### Features

* **agent:** set Anthropic prompt-cache breakpoints on the agent loop ([#31](https://github.com/powabase-ai/agentic/issues/31)) ([5982cc5](https://github.com/powabase-ai/agentic/commit/5982cc59817de4addfe758893e6bd2cbbf7191db))

## [0.4.0](https://github.com/powabase-ai/agentic/compare/v0.3.1...v0.4.0) (2026-09-17)


### Features

* **ingest:** bound PDF extraction memory for hosts that stream page images to a sink ([#30](https://github.com/powabase-ai/agentic/issues/30)) ([1baaf39](https://github.com/powabase-ai/agentic/commit/1baaf39380d49837f9c0d7ebaa5160558abb63c2))


### Performance Improvements

* **ingest:** issue LightOnOCR page requests concurrently ([#28](https://github.com/powabase-ai/agentic/issues/28)) ([9126537](https://github.com/powabase-ai/agentic/commit/9126537b34eed4cb56452093ade095f81ad0f02f))

## [0.3.1](https://github.com/powabase-ai/agentic/compare/v0.3.0...v0.3.1) (2026-08-12)


### Bug Fixes

* **ingest:** add mistral behind lighton in the auto extraction chain ([#26](https://github.com/powabase-ai/agentic/issues/26)) ([83da141](https://github.com/powabase-ai/agentic/commit/83da141706ae7d0924d136d5f8932410751dc53b))

## [0.3.0](https://github.com/powabase-ai/agentic/compare/v0.2.0...v0.3.0) (2026-08-06)


### ⚠ BREAKING CHANGES

* **mcp:** make the MCP client Streamable HTTP compliant ([#16](https://github.com/powabase-ai/agentic/issues/16))

### Bug Fixes

* **ci:** re-run the title check when the head moves ([#19](https://github.com/powabase-ai/agentic/issues/19)) ([2e14948](https://github.com/powabase-ai/agentic/commit/2e14948f78617c06df3a2c7c4473a96ce9304a6b))
* **mcp:** make the MCP client Streamable HTTP compliant ([#16](https://github.com/powabase-ai/agentic/issues/16)) ([4b74f79](https://github.com/powabase-ai/agentic/commit/4b74f79a333da4796bddede6486919a84f9afd45))


### Documentation

* add a contributing guide ([#17](https://github.com/powabase-ai/agentic/issues/17)) ([c9dec22](https://github.com/powabase-ai/agentic/commit/c9dec223b626c23cfcfee76e53e3827452ca0c33))

## [0.2.0](https://github.com/powabase-ai/agentic/compare/v0.1.0...v0.2.0) (2026-08-05)


### Features

* add updated model registry, hard timeout, and agent settings (temperature/max_tokens/timeout) ([6eb3ce8](https://github.com/powabase-ai/agentic/commit/6eb3ce85f6ea887e49418b1a66de64ce1fd9f5df))
* **agent-block:** fail-closed when resolver not injected (IMP-NEW-2) ([bbbc1bb](https://github.com/powabase-ai/agentic/commit/bbbc1bb0ebfb0c7ba2cc54080e4cc1f0be5c22ab))
* **agent:** add Pydantic Message and ReasoningArtifact union ([da46279](https://github.com/powabase-ai/agentic/commit/da462792f6cede9df2100879ee4d9e033758fbe2))
* **agent:** add reasoning_effort param with per-model precheck cache ([5822b9f](https://github.com/powabase-ai/agentic/commit/5822b9f15252a8371a7e31fe312829446c9c93e5))
* **agent:** attach reasoning artifact to msg_dict for intra-run replay ([c1fd8f6](https://github.com/powabase-ai/agentic/commit/c1fd8f6a808e31358e24f76ce2b55ea37bf14b34))
* **agent:** emit step_reset on all three retry paths for FE recovery ([52765ee](https://github.com/powabase-ai/agentic/commit/52765ee6f6bc86d7c53631279600ae628bf2d765))
* **agent:** emit synthetic chunk+reasoning+error on mid-stream failure ([bde0a77](https://github.com/powabase-ai/agentic/commit/bde0a77a03f1dbf47a6d50fdc712266aabf6624e))
* **agent:** expose reasoning_artifact and reasoning_requested on AgentOutput ([331e5a7](https://github.com/powabase-ai/agentic/commit/331e5a7589ac8c2fbc08a85eb9b9b8a69e1afd8c))
* **agentic:** add abort_signal to ExecutionContext for cancellation support ([90017ad](https://github.com/powabase-ai/agentic/commit/90017adfbbf23c730c6b3bf1b8f6eeb00b794b54))
* **agentic:** add approval gate primitives to ExecutionContext ([ba38e43](https://github.com/powabase-ai/agentic/commit/ba38e435df983a810d28064131d3ec9d16cc1849))
* **agentic:** add approval hook type for human-in-the-loop confirmation ([603b403](https://github.com/powabase-ai/agentic/commit/603b40384e7affb18a238db482aa185011ffff30))
* **agentic:** add cache-aware tool ordering for prompt cache stability ([e34609e](https://github.com/powabase-ai/agentic/commit/e34609e8f62d9a0347d80db1ead9ec9449c82ab6))
* **agentic:** add concurrent tool execution and safety caps ([605a301](https://github.com/powabase-ai/agentic/commit/605a301ae157cc277836a84d09d9f891ccece356))
* **agentic:** add context compaction for long conversations ([32aa2f1](https://github.com/powabase-ai/agentic/commit/32aa2f171b816b295b47d044a308eef8392cb9be))
* **agentic:** add DelegateTool for sub-agent delegation in orchestrations ([2e364db](https://github.com/powabase-ai/agentic/commit/2e364dbd789dd3c14959e65b1dea55d727c195cc))
* **agentic:** add error classification for recovery routing ([8232e03](https://github.com/powabase-ai/agentic/commit/8232e03c79c75c62f6d8743dd9d3257680058d38))
* **agentic:** add hook execution engine — HTTP webhook + inline rule ([7ae54c9](https://github.com/powabase-ai/agentic/commit/7ae54c9c7934591ca5e196e54746ac8d68be6ea7))
* **agentic:** add KnowledgeSearchTool class for dynamic KB search ([3e6aece](https://github.com/powabase-ai/agentic/commit/3e6aeceb67145bf7f9a9f6d6731a29e88e273807))
* **agentic:** add LoopState frozen dataclass for structured ReAct loop state ([9c122ab](https://github.com/powabase-ai/agentic/commit/9c122abc92f3e31d90954b3d9e78c1b45191682d))
* **agentic:** add MCP client — tool discovery and execution via JSON-RPC ([bdb0971](https://github.com/powabase-ai/agentic/commit/bdb09719d0f56901889b755ae1b25a1f56297222))
* **agentic:** add McpTool class for MCP server-backed tools ([a681b04](https://github.com/powabase-ai/agentic/commit/a681b0415a71df4c93452ac9789b4773e00fbb18))
* **agentic:** add message normalization for LLM API calls ([867b475](https://github.com/powabase-ai/agentic/commit/867b47529e52695ed305a9e9fb625fd7575ecb97))
* **agentic:** add on_agent_run_complete services hook to AgentBlock ([523e92c](https://github.com/powabase-ai/agentic/commit/523e92c632bd0b0d6c840c02818499ba6bd7e9b1))
* **agentic:** add on_run_complete hook to DelegateTool ([1d8f23c](https://github.com/powabase-ai/agentic/commit/1d8f23c2175257df98cac9b3f3a8671505db0256))
* **agentic:** add prune_messages and model-aware threshold for two-stage context management ([13bafde](https://github.com/powabase-ai/agentic/commit/13bafde18e13824dbde37a54f9b71b31f9822c38))
* **agentic:** add recovery cascade — model fallback, reactive compact, output recovery ([5051f19](https://github.com/powabase-ai/agentic/commit/5051f191bbe835fb80be59adf5db3badd7088195))
* **agentic:** add runtime input rules engine and validate_input() on ToolDefinition ([846e6be](https://github.com/powabase-ai/agentic/commit/846e6be740b9f10ab4f914d9ec7841227938a853))
* **agentic:** add SequentialEngine and ParallelEngine orchestration strategies ([a493ec5](https://github.com/powabase-ai/agentic/commit/a493ec55f9fc6506a2ade522519d11fcd8b63c1c))
* **agentic:** add structured output support — response_format passthrough to LLM ([21ab8bc](https://github.com/powabase-ai/agentic/commit/21ab8bc69d97a324dc61ac8af31b5d5cbbea6801))
* **agentic:** add token budget enforcement with pacing messages ([a6760be](https://github.com/powabase-ai/agentic/commit/a6760bee442bdc563c3fd8a7c4fbd5226cfc44c1))
* **agentic:** add tool base classes — ToolDefinition, BuiltinTool, CustomTool ([3aa2cba](https://github.com/powabase-ai/agentic/commit/3aa2cba5eec40af36f350492e83955de3efb5f4c))
* **agentic:** add tool metadata flags — is_concurrency_safe, is_read_only, is_destructive, max_result_chars ([82e8f25](https://github.com/powabase-ai/agentic/commit/82e8f25fcc1e3b70e50bd4faad32b3f5bcabef21))
* **agentic:** add ToolCallRecord and ReAct fields to AgentOutput ([ad98799](https://github.com/powabase-ai/agentic/commit/ad98799a1c92988087fcec4bd2cc0d51162fcfae))
* **agentic:** ban billing-platform imports via ruff TID rule ([3fff4c2](https://github.com/powabase-ai/agentic/commit/3fff4c2c02ef3fb5bd038a1aa8dbb8473db9e70c))
* **agentic:** implement Orchestration with SupervisorEngine and strategy engine ([736f6bc](https://github.com/powabase-ai/agentic/commit/736f6bcd0425ab21de6b0e5961958a28b54f26e8))
* **agentic:** implement ReAct loop with tool calling, max steps, doom loop detection ([f089af0](https://github.com/powabase-ai/agentic/commit/f089af0412736d122d2670200a9478f6f025baa1))
* **agentic:** integrate rules + hooks into tool execution pipeline ([13807bb](https://github.com/powabase-ai/agentic/commit/13807bb9c9db2148b140f94bbcece91bc4f77239))
* **agentic:** switch default PDF-OCR fallback head from Mistral to LightOnOCR ([#475](https://github.com/powabase-ai/agentic/issues/475)) ([a4e1f9a](https://github.com/powabase-ai/agentic/commit/a4e1f9ae0132750bb77693c08864161f9bcf20ea))
* **agentic:** thread on_delegate_complete hook through orchestration engines ([ae1406a](https://github.com/powabase-ai/agentic/commit/ae1406a028469a93d77c0f72633f475da26a72f1))
* **agentic:** upgrade ExecutionContext with budget, depth limits, event emission ([825540e](https://github.com/powabase-ai/agentic/commit/825540e4af9819ce0da0f10aab53db75b90b35ce))
* **agentic:** wire OnRunStart, OnRunComplete, OnDelegation hook firing points ([e48ea9a](https://github.com/powabase-ai/agentic/commit/e48ea9a1b25c927198f67c5f5625cbdae35a5f90))
* **agent:** naive streaming branch reaches SSE parity with ReAct β ([#274](https://github.com/powabase-ai/agentic/issues/274)) ([60b59ce](https://github.com/powabase-ai/agentic/commit/60b59ce64783eab1d1ee95dfac02e30f2cf11d0d))
* **agent:** suppress assistant-content-as-reasoning emit in streaming ([d1c19fa](https://github.com/powabase-ai/agentic/commit/d1c19fa21d9949c1e8994383f08219eaca9f353b))
* **agent:** wire reasoning_call_kwargs into agent.py call_kwargs ([6208615](https://github.com/powabase-ai/agentic/commit/6208615e606cd2c7affd363f2a04543222b3e514))
* **agent:** wire streaming flag at agent.py:351 ([774250b](https://github.com/powabase-ai/agentic/commit/774250ba567134d149aa026fb344ae4fbccbcafb))
* **billing:** credit system v1.5 — AI-on-us LLM charging + $ display ([24a2693](https://github.com/powabase-ai/agentic/commit/24a2693b162466a8843b828a8691f971b7e0249b))
* **context:** add emit_delta_event for high-volume events ([ccb96c4](https://github.com/powabase-ai/agentic/commit/ccb96c441c0fc83a825f17ade4a610dc4a301f93))
* credit system v1 (billing service + PS integration) ([1d93316](https://github.com/powabase-ai/agentic/commit/1d93316e1ef37513ece6ac8112b7143bdb8354b9))
* **indexing:** persist per-stage LLM cost on indexed_source.stats ([3f44312](https://github.com/powabase-ai/agentic/commit/3f443123ad1c9408184dd66d92092ff0b2ab59c5))
* **ingest:** add LlamaParse (Agentic Plus) extraction method + advanced_ocr billing ([#581](https://github.com/powabase-ai/agentic/issues/581)) ([0951052](https://github.com/powabase-ai/agentic/commit/0951052107108ae87b7547214483ec2b70802baa))
* Iteration 2 — Multi-Agent UI, Schema-Aware DB Tools, Per-Message Traces ([1f33c12](https://github.com/powabase-ai/agentic/commit/1f33c122619ad09c2727a83dbe8d52f271a82530))
* **kb:** catalog-backed model dropdowns with conditional reasoning effort ([#556](https://github.com/powabase-ai/agentic/issues/556)) ([df16056](https://github.com/powabase-ai/agentic/commit/df1605674248e6f6665af4aaa5ff88c965ddff64))
* **kb:** per-source LLM cost tracking on indexed_source.stats ([de85d11](https://github.com/powabase-ai/agentic/commit/de85d110c949ee351e3fc1dd265cdc13afb01f85))
* **llm:** add accumulate_stream utility (content+reasoning paths) ([5c3f8e0](https://github.com/powabase-ai/agentic/commit/5c3f8e0de0a6311385c8b7d9f766fe52ff7a3502))
* **llm:** add CostAccumulator for per-task LLM cost tracking ([2ef5650](https://github.com/powabase-ai/agentic/commit/2ef5650c52441575067167a8e4d7a4c83f75b26e))
* **llm:** add per-provider reasoning_extractor with try/except wrapper ([7a8105f](https://github.com/powabase-ai/agentic/commit/7a8105f30170732d57e2cd9aebf0624e23bad3f5))
* **llm:** add responses/ routing + reasoning_call_kwargs helper ([9fed3ba](https://github.com/powabase-ai/agentic/commit/9fed3bae2990965f20621aefa5e07425d786f728))
* **llm:** add setup module with modify_params=True global ([2fd83d7](https://github.com/powabase-ai/agentic/commit/2fd83d7c471687c2abac73038ba2c60eb4193c02))
* **llm:** defensive reasoning extraction (think tags, THOUGHT prefix, alt field) ([1019bba](https://github.com/powabase-ai/agentic/commit/1019bba63ae442a2d4af4ac5e287786dc5d7c994))
* **llm:** extend accumulate_stream to capture thinking_blocks and provider_specific_fields ([2c083d1](https://github.com/powabase-ai/agentic/commit/2c083d11272fe25be373be3a754b71d7465e57fc))
* **llm:** surface Anthropic reasoning summaries on omitted-display models ([#651](https://github.com/powabase-ai/agentic/issues/651)) ([688f83c](https://github.com/powabase-ai/agentic/commit/688f83ccf2cb260e159a05d3d3f96d85628ffe2d))
* **llm:** tool-call accumulation in accumulate_stream ([86a9ea0](https://github.com/powabase-ai/agentic/commit/86a9ea0b6a5f37edb5175abfa479b578a1faa55b))
* **llm:** wrap accumulate_stream loop in StreamPartialError ([bfdcafd](https://github.com/powabase-ai/agentic/commit/bfdcafd2e6b63e5372d65f6dde78572d61987510))
* **orchestration:** pass reasoning_effort to orchestrator and worker agents ([fd80aa7](https://github.com/powabase-ai/agentic/commit/fd80aa7c848f6d08a7f81a6ebc341211cb74a4a1))
* **oss-p1:** publish pipeline + powabase-agentic distribution (import name unchanged) ([1f18ee6](https://github.com/powabase-ai/agentic/commit/1f18ee66160ecbebce0a230a547998c15c5298ac))
* **pageindex:** plumb reasoning_effort via ContextVar in _llm_completion ([1a0de65](https://github.com/powabase-ai/agentic/commit/1a0de652e972e45753d47736c6d470b69e39a328))
* **pageindex:** read reasoning_effort from indexing_config extra ([bd128f7](https://github.com/powabase-ai/agentic/commit/bd128f7e900d82925474a1ec71e4bde8bf9d5b04))
* **pageindex:** tag tree-building LLM calls with metadata stage="tree" ([7edbd95](https://github.com/powabase-ai/agentic/commit/7edbd95315e09fa92cf23d94ad812038b126709d))
* persist orchestration delegates and workflow AgentBlock runs ([ca8d908](https://github.com/powabase-ai/agentic/commit/ca8d908454a8605eb12e3af450da9790803065aa))
* **retrieval:** per-source min/max limits for knowledge bases ([#533](https://github.com/powabase-ai/agentic/issues/533)) ([46243f1](https://github.com/powabase-ai/agentic/commit/46243f14a398fbb6b5f73209691b1cb9f63905e5))
* token-by-token reasoning + content streaming with v2 ReasoningPill ([#106](https://github.com/powabase-ai/agentic/issues/106)) ([69c6ca7](https://github.com/powabase-ai/agentic/commit/69c6ca77069c161f226cc4975299024afc8acbd3))


### Bug Fixes

* add logging for non-200 HTTP hook responses ([72acdca](https://github.com/powabase-ai/agentic/commit/72acdca64314bba912d98beca1e5d271ce34d18d))
* address 6 critical code review findings ([0b2724d](https://github.com/powabase-ai/agentic/commit/0b2724d6dbabd2724efcfff08bf9349c3f6b7090))
* address critical review findings — identifier injection, approval reset, input validation ([0d779aa](https://github.com/powabase-ai/agentic/commit/0d779aae48112c07a9ba93fb9962cee017b6c448))
* address critical review findings — settings passthrough, env cleanup, key propagation ([ed4b59e](https://github.com/powabase-ai/agentic/commit/ed4b59e77647a9ead06a6cd3ba526e3acc847507))
* **agentic:** correct DelegateTool hook payload shape ([bd3f4b1](https://github.com/powabase-ai/agentic/commit/bd3f4b1912cb2db89e9193a6beafa6b188ad22cb))
* **agentic:** populate output.events and fix step_completed event ordering ([ab895b9](https://github.com/powabase-ai/agentic/commit/ab895b920247cd027c9ff058d6a9ff99630f949f))
* **agent:** naive-streaming follow-ups — terminal reasoning event + token backfill + background-finish parity ([01d80cf](https://github.com/powabase-ai/agentic/commit/01d80cf3f27401ecacca99788c2f2cbf4a9565b7))
* **agent:** pass reasoning_effort to litellm in Agent.stream ([357ec12](https://github.com/powabase-ai/agentic/commit/357ec12396aebbfefa2904a9ac5c94c4e054a3a7))
* **billing:** inject user's BYOK key into copilot + workflow AgentBlock ([3bfd7ac](https://github.com/powabase-ai/agentic/commit/3bfd7ac7aae5151e591fc540f880346568496f2b))
* **billing:** propagate run_id across ThreadPoolExecutor (C4 round 2) ([e29359b](https://github.com/powabase-ai/agentic/commit/e29359b5c174677c0c61012d3baf281c5dc0b75c))
* **cost_accumulator:** read metadata from kwargs.litellm_params.metadata ([1d22e1b](https://github.com/powabase-ai/agentic/commit/1d22e1bee45e71d3338a138dc70c87f391541de9))
* **doc2json:** cap LiteLLM retries to bound memory under rate-limit ([#445](https://github.com/powabase-ai/agentic/issues/445)) ([dc4c80e](https://github.com/powabase-ai/agentic/commit/dc4c80e1ba80cbda6623eed263626d08ec39a5f5))
* **graph_enricher:** batch nodes with as_completed + on_batch_complete hook ([#445](https://github.com/powabase-ai/agentic/issues/445)) ([a5f1a91](https://github.com/powabase-ai/agentic/commit/a5f1a915088783ab8fd3554e27089602e0256b02))
* **graphindex:** tighten embedding batch + doc-description token limits ([b6a5150](https://github.com/powabase-ai/agentic/commit/b6a5150d60ff23b77bc57a17b5ed005058990004))
* handle parallel agent failures and add abort check before merge ([daaa056](https://github.com/powabase-ai/agentic/commit/daaa05617933659a3dfe9d009f7550b1a17005c7))
* **llm:** bump litellm &gt;=1.90.1 (Opus adaptive thinking) + provision OpenRouter platform key ([#649](https://github.com/powabase-ai/agentic/issues/649)) ([59cea0a](https://github.com/powabase-ai/agentic/commit/59cea0a1225c49f8a2cd52283919665053e0e732))
* **llm:** fix agent model catalog + stop forcing OpenAI reasoning summaries ([#520](https://github.com/powabase-ai/agentic/issues/520)) ([37c784b](https://github.com/powabase-ai/agentic/commit/37c784bef8117b91e982c2b53a25ee618c58030d))
* **llm:** resolve bare model names through OpenAI Responses bridge ([a31cd63](https://github.com/powabase-ai/agentic/commit/a31cd63e470e96b51af41540c2818dac2fe979f2))
* orchestration hooks, context-window resolution, and workflow input-mapping bugs ([#1](https://github.com/powabase-ai/agentic/issues/1)) ([1dd3919](https://github.com/powabase-ai/agentic/commit/1dd391923ffeeb2cb2fdc71bee88a253acfc8d43))
* **orchestration:** resolve org-level provider API keys for orchestrator + workers ([5649f1a](https://github.com/powabase-ai/agentic/commit/5649f1a4d78e6c30e193d1a3e633414f9af03bb5))
* **oss-d1:** gate stage-3 -&gt; locked dev env + deselect 2 pre-existing failures ([642a544](https://github.com/powabase-ai/agentic/commit/642a544897bcd99b30cac37de5fd828cf8094c7f))
* **pageindex:** cap LiteLLM retries 3-&gt;0 for bounded memory ([#445](https://github.com/powabase-ai/agentic/issues/445)) ([dba541f](https://github.com/powabase-ai/agentic/commit/dba541f5cfade4838ab12bf9de5b2c8a24bed509))
* **pageindex:** import re — was a masked NameError in start-page helpers ([#445](https://github.com/powabase-ai/agentic/issues/445) task-9 review) ([23b0c1d](https://github.com/powabase-ai/agentic/commit/23b0c1d056eea766b0dd799fc34459d24945ab5b))
* pill rendering wiring + preserve reasoning replay fields in normalization ([fb67174](https://github.com/powabase-ai/agentic/commit/fb67174402f40629de8fb5440e064fb472708cad))
* prevent project-worker pool from wedging silently ([4a65918](https://github.com/powabase-ai/agentic/commit/4a65918291d2fb47887e50204b8af8cb0c1a505d))
* prevent project-worker pool from wedging silently ([ffd7ba7](https://github.com/powabase-ai/agentic/commit/ffd7ba7fdad73e31e8ff31ce0637de06f0a2c32b))
* **reviews:** address PR [#90](https://github.com/powabase-ai/agentic/issues/90) critical + important review findings ([7157687](https://github.com/powabase-ai/agentic/commit/71576875531b72d918bb07ab09090da4a4759e1b))
* **reviews:** address PR [#90](https://github.com/powabase-ai/agentic/issues/90) follow-up review blockers ([a599809](https://github.com/powabase-ai/agentic/commit/a599809949a33afa29d972419668d2244ebc0d43))
* sanitize agent names in DelegateTool names for LLM compatibility ([9254fe8](https://github.com/powabase-ai/agentic/commit/9254fe894bbeb6071fc85f8fb7abb4338daf256e))
* **security:** add IPv6 SSRF protection and fail-closed on blocked hook URLs ([68f9d5f](https://github.com/powabase-ai/agentic/commit/68f9d5fa0b63a6c6835700ba798461faaf45c21b))
* **security:** add SSRF protection on CustomTool and HTTP webhook hooks ([a81e67b](https://github.com/powabase-ai/agentic/commit/a81e67b8145787b89e122fffeeb830ea7703a30e))
* **streaming:** backfill reasoning_tokens for providers that drop it mid-stream ([2aec233](https://github.com/powabase-ai/agentic/commit/2aec2337b72d8fb1008b2251869f25fd77f093ba))


### Performance Improvements

* gthread workers, fix os.environ race, pg-meta optimization ([fc3665f](https://github.com/powabase-ai/agentic/commit/fc3665fab20572fcc6cccea2816190169850d95e))
* switch to gthread workers, fix os.environ race, optimize pg-meta queries ([1a7fa5e](https://github.com/powabase-ai/agentic/commit/1a7fa5e0861ef50f2e3060af6fa214ba2a2720b2))


### Documentation

* install as powabase-agentic + correct clone URL; note dist/import split ([381b2fb](https://github.com/powabase-ai/agentic/commit/381b2fb35ca2177d57f80c5878fb1915c067b3cc))
* **oss-d1:** README reality-refresh (orchestration/workflow ship; framing) + platform_api E-relocation note ([7813e17](https://github.com/powabase-ai/agentic/commit/7813e171e7900fbe483a230d9aa3ed080827715b))
* remove references to a tracker readers cannot open ([57d576e](https://github.com/powabase-ai/agentic/commit/57d576e59fbcbdc681ea13b73c27c35370f2b3eb))
* remove references to a tracker readers cannot open ([af4bf7d](https://github.com/powabase-ai/agentic/commit/af4bf7dcdd05adac0abd941f519eae0a2976b1c1))
