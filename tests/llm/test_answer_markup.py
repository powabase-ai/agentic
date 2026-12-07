"""The final-answer rule: trailing end-of-turn tokens are stripped, an answer
in which tool-call markup starts the text or a line (outside a code fence),
or that holds a complete Kimi call outside code, is withheld, any other text
ships as written; and the streamed form of the rule
agrees with it at every split of the text, in time linear in its length."""

from __future__ import annotations

import time

import pytest

from agentic.llm import clean_final_answer
from agentic.llm.answer_markup import StreamingAnswerFilter

# Tool calls written as text, one per model family. Invented arguments.
TOOL_CALL_MARKUP = {
    "kimi_sections": (
        "Let me search.\n<|tool_calls_section_begin|><|tool_call_begin|>"
        'functions.search:0<|tool_call_argument_begin|>{"q": "invented"}'
        "<|tool_call_end|><|tool_calls_section_end|>"
    ),
    "kimi_k3_1": 'Checking.\n<|open|>search<|sep|>{"query": "invented"}<|close|>',
    "kimi_k3_1_nested": (
        '<|open|>tools<|sep|><|open|>call tool="lookup" index="1"<|sep|>'
        '<|open|>argument key="q"<|sep|>x<|close|>argument<|sep|><|close|>'
    ),
    "generic_tool_call": '<|tool_call|>{"name": "search", "arguments": {}}',
    "generic_tool_dash_call": '<|tool-call|>{"name": "search"}',
    "llama_python_tag": '<|python_tag|>{"name": "search", "parameters": {}}',
    "indented": 'Searching:\n   <|python_tag|>{"name": "search", "parameters": {}}',
    # A complete Kimi call counts anywhere outside code, also after prose on
    # the same line.
    "kimi_inline_section": (
        "Let me search. <|tool_calls_section_begin|><|tool_call_begin|>"
        'functions.search:0<|tool_call_argument_begin|>{"q": "invented"}'
        "<|tool_call_end|><|tool_calls_section_end|>"
    ),
    "kimi_inline_section_spaced": (
        "Done <|tool_calls_section_begin|>\n  <|tool_call_begin|>functions.x:0"
    ),
    "kimi_inline_open": 'Checking.<|open|>search<|sep|>{"query": "invented"}<|close|>',
    "kimi_inline_after_a_closed_span": "See `x`, then <|open|>search<|sep|>{}",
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

# Answers that quote tool-call markup: in prose, in a code span, in a fenced
# code block, or after text on the same line. They ship as written.
QUOTED_MARKUP = [
    "Mistral prefixes a call with [TOOL_CALLS] and a JSON list.",
    "GLM wraps calls in `<tool_call>name<arg_key>k</arg_key>` tags.",
    "GLM wraps calls in <tool_call>name<arg_key>k</arg_key> tags.",
    "Llama 3 starts a built-in call with `<|python_tag|>`; gpt-oss ends with "
    "`<|call|>`; Kimi opens a section with `<|tool_calls_section_begin|>`.",
    "Kimi K3.1 writes `<|open|>name<|sep|>{...}<|close|>`.",
    "DeepSeek: `" + "｜".join(["<", "tool▁calls▁begin", ">"]) + "`.",
    # A single Kimi token in prose, or both in prose apart.
    "Kimi opens a call with <|tool_call_begin|> in its template.",
    "Kimi opens a section with <|tool_calls_section_begin|> and then a call.",
    "Kimi K3.1 uses <|open|> and <|sep|> around a name.",
    "Kimi K3.1 opens with <|open|>",
    # A complete Kimi call in a code span or a fenced block.
    "Kimi writes `<|tool_calls_section_begin|><|tool_call_begin|>` first.",
    "Inline: ``<|open|>search<|sep|>{}`` and more.",
    "Unclosed span: `<|open|>search<|sep|>{}",
    "Kimi:\n```\nLet me search. <|tool_calls_section_begin|><|tool_call_begin|>x\n```",
    'Formats:\n```\n[TOOL_CALLS][{"name": "x"}]\n<|python_tag|>{}\n```\nDone.',
    "Formats:\n~~~text\n<tool_call>x\n<arg_key>k</arg_key>\n~~~\n",
    "  ```\n<|open|>a<|sep|>\n  ```",
    "Unclosed fence:\n```\n<|python_tag|>{}",
    # A two-part opener whose second part comes too late is prose.
    "<tool_call>" + "x" * 300 + "<arg_key>",
    "<|open|>" + "x" * 300 + "<|sep|>",
    "<tool_call>search</tool_call> then <arg_key>",
    "<|channel|>final\nthe answer to=be",
]

# Markup at a line start outside a fence, after a fence closed.
AFTER_A_FENCE = "Example:\n```\n<|python_tag|>{}\n```\n<|python_tag|>{}"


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


@pytest.mark.parametrize("text", QUOTED_MARKUP)
def test_quoted_markup_ships_as_written(text):
    assert clean_final_answer(text) == text


def test_markup_after_a_closed_fence_is_withheld():
    assert clean_final_answer(AFTER_A_FENCE) is None


def test_a_backtick_fence_with_a_backtick_in_its_info_is_no_fence():
    assert clean_final_answer("```a`b\n<|python_tag|>{}") is None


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
    *QUOTED_MARKUP,
    AFTER_A_FENCE,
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
    assert shown == "Let me search.\n"


def test_text_after_an_inline_kimi_call_is_not_streamed():
    shown, withheld = _stream(TOOL_CALL_MARKUP["kimi_inline_section"], [6, 20, 40])
    assert withheld
    assert shown == "Let me search. "


@pytest.mark.parametrize(
    "opener",
    [
        "<tool_call>",
        "<|open|>",
        "x <tool_call>",
        "x <|open|>",
        "x <|tool_calls_section_begin|>",
        "x `",
    ],
)
def test_a_long_answer_after_an_opener_streams_in_linear_time(opener):
    """An opener whose second part never comes is held for at most
    _TWO_PART_REACH characters, then shown as prose; each delta is read
    once, so 200k characters in 4-character deltas take well under a
    second."""
    text = opener + "y" * 200_000
    shown: list[str] = []
    answer_filter = StreamingAnswerFilter(shown.append)
    started = time.process_time()
    for i in range(0, len(text), 4):
        answer_filter.feed(text[i : i + 4])
        if i == 2_000:
            # Shown as it arrives, not at the end.
            assert len("".join(shown)) > 1_000
    shown_before_the_end = len("".join(shown))
    answer_filter.finish()
    assert time.process_time() - started < 1.0
    assert shown_before_the_end > len(text) - 300
    assert "".join(shown) == text


def test_prose_quoting_an_opener_streams_as_it_arrives():
    prose = "The quick brown fox jumps over the lazy dog. " * 600
    text = "GLM wraps calls in `<tool_call>` tags. " + prose
    shown: list[str] = []
    answer_filter = StreamingAnswerFilter(shown.append)
    for i in range(0, len(text), 4):
        answer_filter.feed(text[i : i + 4])
    assert "".join(shown) == text


def test_an_opener_is_held_until_its_reach_passes():
    shown: list[str] = []
    answer_filter = StreamingAnswerFilter(shown.append)
    answer_filter.feed("Intro.\n<tool_call>search\n")
    assert "".join(shown) == "Intro.\n"
    answer_filter.feed("x" * 300)
    assert "".join(shown).startswith("Intro.\n<tool_call>search\nxx")


def test_a_prose_token_streams_once_text_follows_it():
    shown: list[str] = []
    answer_filter = StreamingAnswerFilter(shown.append)
    answer_filter.feed("It ends with <|endoftext|>")
    assert "".join(shown) == "It ends with "
    answer_filter.feed(" in GPT-2.")
    assert "".join(shown) == "It ends with <|endoftext|> in GPT-2."
