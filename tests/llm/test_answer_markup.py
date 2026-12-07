"""The final-answer rule: trailing end-of-turn tokens are stripped, an answer
with tool-call markup is withheld, any other text ships as written; and the
streamed form of the rule agrees with it at every split of the text."""

from __future__ import annotations

import pytest

from agentic.llm import clean_final_answer
from agentic.llm.answer_markup import StreamingAnswerFilter

# Tool calls written as text, one per model family. Invented arguments.
TOOL_CALL_MARKUP = {
    "kimi_sections": (
        "Let me search. <|tool_calls_section_begin|><|tool_call_begin|>"
        'functions.search:0<|tool_call_argument_begin|>{"q": "invented"}'
        "<|tool_call_end|><|tool_calls_section_end|>"
    ),
    "kimi_k3_1": 'Checking.<|open|>search<|sep|>{"query": "invented"}<|close|>',
    "kimi_k3_1_nested": (
        '<|open|>tools<|sep|><|open|>call tool="lookup" index="1"<|sep|>'
        '<|open|>argument key="q"<|sep|>x<|close|>argument<|sep|><|close|>'
    ),
    "generic_tool_call": '<|tool_call|>{"name": "search", "arguments": {}}',
    "generic_tool_dash_call": '<|tool-call|>{"name": "search"}',
    "llama_python_tag": '<|python_tag|>{"name": "search", "parameters": {}}',
    "gpt_oss_call": (
        "<|channel|>commentary to=functions.search <|constrain|>json"
        '<|message|>{"q": "x"}<|call|>'
    ),
    "glm": (
        "I will look that up.\n<tool_call>search\n<arg_key>query</arg_key>\n"
        "<arg_value>invented</arg_value>\n</tool_call>"
    ),
    "mistral": '[TOOL_CALLS][{"name": "search", "arguments": {"q": "x"}}]',
    "deepseek": (
        "｜".join(["<", "tool▁calls▁begin", ">"])
        + "｜".join(["<", "tool▁call▁begin", ">"])
        + "function"
        + "｜".join(["<", "tool▁sep", ">"])
        + 'search\n```json\n{"q": "x"}\n```'
        + "｜".join(["<", "tool▁call▁end", ">"])
    ),
}

# Answers that end in end-of-turn tokens: (raw, cleaned).
TRAILING_END_OF_TURN = {
    "im_end": ("Done.<|im_end|>", "Done."),
    "end": ("Done.<|end|>", "Done."),
    "eot_id": ("Done.<|eot_id|>", "Done."),
    "eom_id": ("Done.<|eom_id|>", "Done."),
    "endoftext": ("The answer is 4.<|endoftext|>", "The answer is 4."),
    "several_and_whitespace": ("Done.<|im_end|>\n<|endoftext|>\n", "Done."),
    "space_before_is_kept": ("Done. <|eot_id|>", "Done. "),
    "only_a_token": ("<|end|>", ""),
    "deepseek_end": (
        "Done." + "｜".join(["<", "end▁of▁sentence", ">"]),
        "Done.",
    ),
}

# Answers that ship as written.
ORDINARY = [
    "Plain answer [1].",
    "GPT-2 marks the end of a document with the token `<|endoftext|>`.",
    "Use `<|im_end|>` to close a turn in ChatML, then start the next one.",
    "a <| b |> c",
    "x || y, a < b, c > d, [x](https://example.com)",
    "The tag <tool_call> wraps a call in some templates; see </tool_call>.",
    "<|im_start|>user is how ChatML opens a turn.",
    "",
    "Ends with an opener <",
    "Ends with a bracket [",
    "Ends with <|open|> and nothing after it",
    "Ends with <|im_e",
]


@pytest.mark.parametrize("text", TOOL_CALL_MARKUP.values(), ids=TOOL_CALL_MARKUP)
def test_tool_call_markup_is_withheld(text):
    assert clean_final_answer(text) is None


@pytest.mark.parametrize(
    ("raw", "cleaned"), TRAILING_END_OF_TURN.values(), ids=TRAILING_END_OF_TURN
)
def test_trailing_end_of_turn_tokens_are_stripped(raw, cleaned):
    assert clean_final_answer(raw) == cleaned


@pytest.mark.parametrize("text", ORDINARY)
def test_other_text_ships_as_written(text):
    assert clean_final_answer(text) == text


def test_none_stays_none():
    assert clean_final_answer(None) is None


def _stream(text: str, cuts: list[int]) -> tuple[str, bool]:
    shown: list[str] = []
    answer_filter = StreamingAnswerFilter(shown.append)
    bounds = [0, *cuts, len(text)]
    for start, end in zip(bounds, bounds[1:], strict=False):
        answer_filter.feed(text[start:end])
    answer_filter.finish()
    return "".join(shown), answer_filter.withheld


_ALL_TEXTS = [
    *TOOL_CALL_MARKUP.values(),
    *(raw for raw, _ in TRAILING_END_OF_TURN.values()),
    *ORDINARY,
    "Before.<|im_end|> After the token.",
    "<tool_call>search</tool_call> then text, and <arg_key> later",
]


@pytest.mark.parametrize("text", _ALL_TEXTS)
def test_the_stream_agrees_with_the_rule_at_every_split(text):
    """Whatever the deltas: without markup, the streamed text is the cleaned
    answer; with markup, the stream is withheld and never shows the markup."""
    expected = clean_final_answer(text)
    splits = [[], *[[i] for i in range(1, len(text))]]
    splits.append(list(range(1, len(text))))  # one character per delta
    for cuts in splits:
        shown, withheld = _stream(text, cuts)
        if expected is None:
            assert withheld, cuts
            assert clean_final_answer(shown) is not None, cuts
            assert text.startswith(shown), cuts
        else:
            assert not withheld, cuts
            assert shown == expected, cuts


def test_text_after_tool_call_markup_is_not_streamed():
    shown, withheld = _stream(TOOL_CALL_MARKUP["kimi_sections"], [6, 15, 40])
    assert withheld
    assert shown == "Let me search. "


def test_a_prose_token_streams_once_text_follows_it():
    shown: list[str] = []
    answer_filter = StreamingAnswerFilter(shown.append)
    answer_filter.feed("It ends with <|endoftext|>")
    assert "".join(shown) == "It ends with "
    answer_filter.feed(" in GPT-2.")
    assert "".join(shown) == "It ends with <|endoftext|> in GPT-2."
