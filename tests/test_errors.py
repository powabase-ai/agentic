import pytest

from agentic.agent.errors import (
    classify_error,
    classify_finish_reason,
    is_request_too_large,
    is_too_many_images,
)


class TestClassifyError:
    def test_rate_limit(self):
        from litellm.exceptions import RateLimitError

        error = RateLimitError(
            message="rate limited", llm_provider="anthropic", model="claude-sonnet-4-6"
        )
        assert classify_error(error) == "rate_limit"

    def test_context_overflow_from_message(self):
        error = Exception("prompt is too long: 200000 tokens > 100000 maximum")
        assert classify_error(error) == "prompt_too_long"

    def test_context_overflow_413(self):
        error = Exception("Error code: 413")
        assert classify_error(error) == "prompt_too_long"

    def test_context_overflow_stated_as_exceeding_the_context_window(self):
        # Lyceum's wording, as litellm raises it. The error carries no code
        # and the type of every other bad request, and its token counts must
        # not be read as a status code.
        error = Exception(
            "litellm.BadRequestError: LyceumException - Error code: 400 - "
            "{'error': {'message': \"This conversation (1,500,503 tokens) "
            "exceeds the model's context window (1,000,000 tokens). Please "
            "reduce the conversation length or switch to a model with a "
            "larger context window.\", 'type': 'bad_request_error', "
            "'param': None}}"
        )
        assert classify_error(error) == "prompt_too_long"
        assert not is_request_too_large(error)

    def test_context_overflow_with_an_escaped_apostrophe(self):
        # The text is the repr of the response body: once the message also
        # holds a double quote, repr writes the apostrophe as \'.
        body = {
            "error": {
                "message": (
                    "This conversation (1,056,001 tokens) exceeds the model's "
                    'context window (1,000,000 tokens). Try "compact".'
                ),
                "type": "bad_request_error",
                "param": None,
            }
        }
        error = Exception(f"LyceumException - Error code: 400 - {body!r}")
        assert "model\\'s" in str(error)
        assert classify_error(error) == "prompt_too_long"

    def test_context_overflow_with_a_typographic_apostrophe(self):
        error = Exception(
            "This conversation (1,056,001 tokens) exceeds the model\u2019s "
            "context window (1,000,000 tokens)."
        )
        assert classify_error(error) == "prompt_too_long"

    def test_a_missing_provider_key_is_unrecoverable(self):
        from agentic.llm import MissingProviderKeyError

        error = MissingProviderKeyError(
            "lyceum/z-ai/glm-5.3-flash", "lyceum", "LYCEUM_API_KEY"
        )
        assert classify_error(error) == "unrecoverable"

    def test_a_missing_provider_key_is_unrecoverable_by_its_type(self):
        """By type, whatever the model id in its message: one with "500" in
        it would otherwise read as a server error and start a fallback."""
        from agentic.llm import MissingProviderKeyError

        error = MissingProviderKeyError(
            "lyceum/vendor/model-500b", "lyceum", "LYCEUM_API_KEY"
        )
        assert classify_error(Exception(str(error))) == "model_error"
        assert classify_error(error) == "unrecoverable"

    def test_request_too_large_from_provider_error_type(self):
        # A request over the provider's byte limit is a context problem the
        # reactive path can shrink, not an unrecoverable error.
        error = Exception(
            'AnthropicException - {"type":"error","error":{"type":'
            '"request_too_large","message":"Request exceeds the maximum '
            'allowed number of bytes."}}'
        )
        assert classify_error(error) == "prompt_too_long"

    def test_many_image_refusal_is_recoverable(self):
        # Refused because an image is over the stricter limit that applies to
        # a request with many images: sending fewer images clears it.
        error = Exception(
            'AnthropicException - {"type":"error","error":{"type":'
            '"invalid_request_error","message":"image dimensions exceed the '
            'limit for many-image requests: 2000 pixels"}}'
        )
        assert classify_error(error) == "prompt_too_long"
        assert is_too_many_images(error)
        assert not is_request_too_large(error)

    def test_max_output_tokens(self):
        error = Exception("max_tokens")
        assert classify_error(error) == "max_output_tokens"

    def test_model_error(self):
        error = Exception("Internal server error")
        assert classify_error(error) == "model_error"

    def test_unrecoverable(self):
        error = Exception("Invalid API key")
        assert classify_error(error) == "unrecoverable"

    def test_none_returns_none(self):
        assert classify_error(None) is None


class TestClassifyFinishReason:
    def test_max_tokens_finish_reason(self):
        assert classify_finish_reason("length") == "max_output_tokens"

    def test_stop_finish_reason(self):
        assert classify_finish_reason("stop") is None

    def test_tool_calls_finish_reason(self):
        assert classify_finish_reason("tool_calls") is None


class TestClassifyTimeout:
    # litellm's OpenAI/Azure paths append "timeout value=…, time taken=… seconds"
    # to a Timeout's message, so digits there must not be read as status codes.
    @pytest.mark.parametrize("seconds", ["413.2", "500.03", "502.9"])
    def test_a_timeout_is_unrecoverable_whatever_its_message_says(self, seconds):
        import litellm

        error = litellm.Timeout(
            message=f"Request timed out. - timeout value=600, time taken={seconds} seconds",
            model="gpt-4o-mini",
            llm_provider="openai",
        )
        assert classify_error(error) == "unrecoverable"


class TestRequestTooLarge:
    """A request refused for its size in bytes is told apart from one that is
    over the context window: the loop answers it by sending fewer images."""

    @pytest.mark.parametrize(
        "message",
        [
            'AnthropicException - {"type":"error","error":{"type":'
            '"request_too_large","message":"Request exceeds the maximum '
            'allowed number of bytes."}}',
            "413 Request Entity Too Large",
            "Payload Too Large",
            "HTTP 413: Content Too Large",
            "Request too large",
            # Lyceum (measured 2026-12-08), as litellm words it.
            "litellm.BadRequestError: LyceumException - Error code: 413 - "
            "{'error': {'message': 'request body too large', 'type': "
            "'request_entity_too_large_error', 'param': None}}",
            '{"error":{"message":"request body too large","type":'
            '"request_entity_too_large_error","param":null}}',
        ],
    )
    def test_size_refusals(self, message):
        assert is_request_too_large(Exception(message))
        assert classify_error(Exception(message)) == "prompt_too_long"

    def test_status_code_413(self):
        error = type("E", (Exception,), {"status_code": 413})("refused")
        assert is_request_too_large(error)
        assert classify_error(error) == "prompt_too_long"

    @pytest.mark.parametrize(
        "message",
        [
            "prompt is too long: 204130 tokens > 200000 maximum",
            "context_length_exceeded",
            "This model's maximum context length is 128000 tokens",
            "Internal server error",
        ],
    )
    def test_other_errors_are_not_size_refusals(self, message):
        assert not is_request_too_large(Exception(message))
        assert not is_too_many_images(Exception(message))

    def test_none(self):
        assert not is_request_too_large(None)
        assert not is_too_many_images(None)
