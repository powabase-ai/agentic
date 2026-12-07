"""A short text part directly before an image in a tool result travels with it.

A tool's role-"tool" message must be a string, so a multimodal tool result is
split: its text goes in the tool message and its images in a user message
appended after all tool messages (``_build_tool_message``). That split used to
send *every* text part to the tool message, so a caption written for one image
-- a knowledge-search result labelling each page image with its page number,
say -- arrived in a different message from the image it named, and the model
could only line the two up by counting.

Now a short, non-empty text part that sits directly before an image part is
that image's caption: it moves to the images message, directly before its
image, and is left out of the tool message, so the model sees it exactly once,
next to the image. Every other text part stays in the tool message as before.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agentic import Agent
from agentic.agent.agent import (
    _IMAGE_CAPTION_MAX_CHARS,
    _RETRIEVED_IMAGES_TEXT,
    _build_tool_message,
    _is_retrieved_images_message,
)
from agentic.agent.tools import BuiltinTool


def _text(text: str) -> dict:
    return {"type": "text", "text": text}


def _image(tag: str) -> dict:
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{tag}"}}


HEADER = "  [3] [Section: Terms of delivery | Pages: 264-265]"
PAGED_RESULT = [
    _text("Retrieved context from knowledge base:"),
    _text(HEADER),
    _text("PDF page 264:"),
    _image("P264"),
    _text("PDF page 265:"),
    _image("P265"),
]


def _all_text(*messages: dict) -> str:
    parts = []
    for m in messages:
        content = m.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            parts.extend(b["text"] for b in content if b.get("type") == "text")
    return "\n".join(parts)


class TestBuildToolMessage:
    def test_each_caption_moves_directly_before_its_image(self):
        tool_msg, images_msg = _build_tool_message("c1", PAGED_RESULT)

        assert images_msg == {
            "role": "user",
            "content": [
                _text(_RETRIEVED_IMAGES_TEXT),
                _text("PDF page 264:"),
                _image("P264"),
                _text("PDF page 265:"),
                _image("P265"),
            ],
        }

    def test_the_tool_message_keeps_the_other_text(self):
        tool_msg, _ = _build_tool_message("c1", PAGED_RESULT)

        assert tool_msg == {
            "role": "tool",
            "tool_call_id": "c1",
            "content": f"Retrieved context from knowledge base:\n{HEADER}",
        }

    def test_each_caption_is_seen_exactly_once(self):
        tool_msg, images_msg = _build_tool_message("c1", PAGED_RESULT)

        text = _all_text(tool_msg, images_msg)
        assert text.count("PDF page 264:") == 1
        assert text.count("PDF page 265:") == 1
        assert text.count(HEADER) == 1

    def test_the_images_message_is_still_recognised_as_the_loops(self):
        _, images_msg = _build_tool_message("c1", PAGED_RESULT)

        assert _is_retrieved_images_message(images_msg)

    def test_a_long_text_before_an_image_stays_in_the_tool_message(self):
        passage = "clause text " * 40
        assert len(passage) > _IMAGE_CAPTION_MAX_CHARS

        tool_msg, images_msg = _build_tool_message("c1", [_text(passage), _image("A")])

        assert tool_msg["content"] == passage
        assert images_msg["content"] == [_text(_RETRIEVED_IMAGES_TEXT), _image("A")]

    def test_a_caption_at_the_limit_moves(self):
        caption = "x" * _IMAGE_CAPTION_MAX_CHARS

        tool_msg, images_msg = _build_tool_message(
            "c1", [_text("intro"), _text(caption), _image("A")]
        )

        assert tool_msg["content"] == "intro"
        assert images_msg["content"][1:] == [_text(caption), _image("A")]

    @pytest.mark.parametrize("blank", ["", "   \n"])
    def test_a_blank_text_before_an_image_does_not_move(self, blank):
        # An empty text block is refused by some providers; it stays where it
        # always went.
        tool_msg, images_msg = _build_tool_message(
            "c1", [_text("intro"), _text(blank), _image("A")]
        )

        assert tool_msg["content"] == f"intro\n{blank}"
        assert images_msg["content"] == [_text(_RETRIEVED_IMAGES_TEXT), _image("A")]

    def test_text_after_the_last_image_stays_in_the_tool_message(self):
        tool_msg, images_msg = _build_tool_message(
            "c1", [_text("PDF page 1:"), _image("A"), _text("[search note]")]
        )

        assert tool_msg["content"] == "[search note]"
        assert images_msg["content"][1:] == [_text("PDF page 1:"), _image("A")]

    def test_an_image_without_a_caption_follows_a_captioned_one(self):
        tool_msg, images_msg = _build_tool_message(
            "c1", [_text("intro"), _text("PDF page 1:"), _image("A"), _image("B")]
        )

        assert tool_msg["content"] == "intro"
        assert images_msg["content"][1:] == [
            _text("PDF page 1:"),
            _image("A"),
            _image("B"),
        ]

    def test_only_captions_leaves_the_placeholder_tool_text(self):
        tool_msg, images_msg = _build_tool_message(
            "c1", [_text("PDF page 1:"), _image("A")]
        )

        assert tool_msg["content"] == "[Retrieved multimodal content]"
        assert images_msg["content"][1:] == [_text("PDF page 1:"), _image("A")]

    def test_a_text_only_list_is_unchanged(self):
        tool_msg, images_msg = _build_tool_message("c1", [_text("a"), _text("b")])

        assert tool_msg["content"] == "a\nb"
        assert images_msg is None

    def test_a_string_result_is_unchanged(self):
        tool_msg, images_msg = _build_tool_message("c1", "plain")

        assert tool_msg == {"role": "tool", "tool_call_id": "c1", "content": "plain"}
        assert images_msg is None


# --- Through the ReAct loop ------------------------------------------------
#
# The loop runs in ``run()``; the LLM response there is read either from a
# plain response or assembled from a stream, so the run is checked both ways.


def _plain_tool_call(name: str, arguments: str):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=None,
                    role="assistant",
                    tool_calls=[
                        SimpleNamespace(
                            id="call_1",
                            type="function",
                            function=SimpleNamespace(name=name, arguments=arguments),
                        )
                    ],
                ),
                finish_reason="tool_calls",
            )
        ],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


def _plain_answer(content: str):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=content, role="assistant", tool_calls=None
                ),
                finish_reason="stop",
            )
        ],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


def _streamed_tool_call(name: str, arguments: str):
    from tests.fixtures.streams import (
        fake_stream,
        finish_chunk,
        role_chunk,
        tool_call_chunks,
        usage_chunk,
    )

    return fake_stream(
        role_chunk(),
        *tool_call_chunks(name=name, args=json.loads(arguments), frag_count=2),
        finish_chunk("tool_calls"),
        usage_chunk(prompt_tokens=10, completion_tokens=5),
    )


def _streamed_answer(content: str):
    from tests.fixtures.streams import (
        content_chunks,
        fake_stream,
        finish_chunk,
        role_chunk,
        usage_chunk,
    )

    return fake_stream(
        role_chunk(),
        *content_chunks(content, fragments=2),
        finish_chunk("stop"),
        usage_chunk(prompt_tokens=10, completion_tokens=5),
    )


@pytest.fixture(params=["plain", "streaming"])
def mode(request, monkeypatch):
    if request.param == "streaming":
        monkeypatch.setenv("AGENT_LLM_STREAMING_ENABLED", "true")
    return request.param


@patch("agentic.agent.agent.litellm")
def test_run_sends_each_caption_next_to_its_image(mock_litellm, mode):
    args = '{"query": "delivery terms"}'
    if mode == "streaming":
        first, second = _streamed_tool_call("search", args), _streamed_answer("Done.")
    else:
        first, second = _plain_tool_call("search", args), _plain_answer("Done.")
    mock_litellm.completion.side_effect = [first, second]
    tool = BuiltinTool(
        name="search",
        description="Search",
        input_schema={"type": "object", "properties": {"query": {"type": "string"}}},
        handler=lambda args, ctx: list(PAGED_RESULT),
    )

    output = Agent(model="gpt-4o-mini", system_prompt="You are helpful.").run(
        "What are the delivery terms?", tools={"search": tool}
    )

    assert output.status.is_success(), output.error
    messages = mock_litellm.completion.call_args_list[1].kwargs["messages"]
    tool_at = next(i for i, m in enumerate(messages) if m["role"] == "tool")
    assert "PDF page" not in messages[tool_at]["content"]
    assert HEADER in messages[tool_at]["content"]
    images_msg = messages[tool_at + 1]
    assert images_msg["role"] == "user"
    content = images_msg["content"]
    for page, tag in ((264, "P264"), (265, "P265")):
        at = content.index(_image(tag))
        assert content[at - 1] == _text(f"PDF page {page}:")
    assert _all_text(*messages).count("PDF page 264:") == 1
    # The recorded tool result is what the tool returned.
    assert output.tool_calls[-1].result == PAGED_RESULT
