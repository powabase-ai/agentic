"""Chat-template markup in a model's final answer.

A provider is meant to consume a model's chat-template tokens. Two kinds can
still reach the answer text:

- an end-of-turn token at the very end (``<|im_end|>``, ``<|end|>``,
  ``<|eot_id|>``, ...): the answer before it is complete, and the token is
  stripped;
- tool-call markup (``<|tool_call_begin|>``, ``<|python_tag|>``,
  ``[TOOL_CALLS]``, ...): the model wrote a tool call as text that the
  provider did not parse. That text is not an answer, and is withheld.

Any other ``<|word|>`` is left alone, so an answer that mentions a token in
prose ("GPT-2 ends a document with ``<|endoftext|>``.") ships as written.

``clean_final_answer`` is the rule, public so a host or an app can apply the
same one to text it holds. The agent loop applies it to every final answer,
and ``StreamingAnswerFilter`` applies it to streamed content deltas, so what a
stream shows and what the run returns agree.
"""

from __future__ import annotations

import re
from collections.abc import Callable

__all__ = ["clean_final_answer"]

# DeepSeek spells its tokens with a full-width bar (U+FF5C) and U+2581 for
# the spaces: <｜tool▁calls▁begin｜>, <｜end▁of▁sentence｜>.
_FW = "｜"
_SP = "▁"

# End-of-turn tokens, stripped when nothing but whitespace and other such
# tokens follows them.
_END_OF_TURN = (
    r"<\|(?:im_end|end|eot_id|eom_id|endoftext|end_of_text|end_of_turn|eos)\|>"
    rf"|<{_FW}end{_SP}of{_SP}sentence{_FW}>"
)
_TRAILING_END_OF_TURN = re.compile(rf"(?:(?:{_END_OF_TURN})\s*)+\Z")

# Tool-call markup. Any match withholds the answer.
_TOOL_CALL_MARKUP = re.compile(
    "|".join(
        (
            # Kimi's sections and calls (<|tool_calls_section_begin|>,
            # <|tool_call_begin|>, <|tool_call_argument_begin|>, ...) and the
            # generic <|tool_call|>, <|tool-call|>.
            r"<\|tool[_-]call[A-Za-z0-9_-]*\|>",
            # Kimi K3.1: <|open|>name<|sep|>{...}<|close|>.
            r"<\|open\|>[\s\S]*?<\|(?:sep|close)\|>",
            # Llama 3's built-in tool call.
            r"<\|python_tag\|>",
            # gpt-oss (harmony) ends a tool call with <|call|>.
            r"<\|call\|>",
            # GLM: <tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value>.
            r"<tool_call>(?:(?!</tool_call>)[\s\S])*?<arg_key>",
            # Mistral.
            r"\[TOOL_CALLS\]",
            # DeepSeek: <｜tool▁calls▁begin｜>, <｜tool▁call▁begin｜>,
            # <｜tool▁sep｜>, ...
            rf"<{_FW}tool{_SP}[^{_FW}<>]{{1,40}}{_FW}>",
        )
    )
)


def clean_final_answer(text: str | None) -> str | None:
    """``text`` as a final answer may be shown: None when it contains
    tool-call markup (a tool call the model wrote as text), else ``text``
    without the end-of-turn tokens it ends with (``<|im_end|>``, ``<|end|>``,
    ``<|eot_id|>``, ...). Whitespace before the first of those tokens is
    kept. Any other text, including a ``<|word|>`` in prose, is returned as
    it is. None stays None."""
    if text is None:
        return None
    if _TOOL_CALL_MARKUP.search(text):
        return None
    return _TRAILING_END_OF_TURN.sub("", text)


# ----- streaming -----

# Openers a delta can end partway through: held until the next delta shows
# what they become.
_OPENERS = ("<|", f"<{_FW}", "<tool_call>", "[TOOL_CALLS]")
# A bar token that has not closed yet (``<|im_e``, ``<|im_end|``), at the end
# of the text.
_OPEN_BAR_TOKEN = re.compile(rf"(?:<\||<{_FW})[^\s|{_FW}<>]{{0,64}}(?:\||{_FW})?\Z")
# The first half of two-part markup, held until it is resolved (or the stream
# ends): <|open|> becomes markup at <|sep|> or <|close|>, <tool_call> at
# <arg_key> and stays text at </tool_call>.
_KIMI_OPEN = re.compile(r"<\|open\|>")
_GLM_OPEN = re.compile(r"<tool_call>(?![\s\S]*?</tool_call>)")


def _held_from(pending: str) -> int:
    """Where the part of ``pending`` that may not be shown yet begins
    (``len(pending)`` when all of it may)."""
    held = len(pending)
    # An opener cut off at the end of the delta.
    tail_start = max(0, len(pending) - max(len(o) for o in _OPENERS))
    for i in range(tail_start, len(pending)):
        tail = pending[i:]
        if any(o.startswith(tail) and o != tail for o in _OPENERS):
            held = i
            break
    bar = _OPEN_BAR_TOKEN.search(pending)
    if bar:
        held = min(held, bar.start())
    # Two-part markup not resolved yet.
    for opener in (_KIMI_OPEN, _GLM_OPEN):
        found = opener.search(pending)
        if found:
            held = min(held, found.start())
    # End-of-turn tokens that may yet be the end of the answer.
    trailing = _TRAILING_END_OF_TURN.search(pending[:held])
    if trailing:
        held = trailing.start()
    return held


class StreamingAnswerFilter:
    """``clean_final_answer`` applied to a stream of content deltas.

    ``feed`` each delta; ``finish`` when the stream ends. ``emit`` receives
    the text that may be shown. Text that may turn out to be markup (an
    opener cut off at the end of a delta, end-of-turn tokens with nothing
    after them yet, the first half of two-part markup) is held until the next
    delta resolves it. Once tool-call markup appears nothing more is emitted,
    so the markup itself is never shown. Text before it may have been (text
    in the delta that completes the markup is not), and the host withdraws
    it when the run reports the answer withheld.

    Without markup, the emitted text is exactly ``clean_final_answer`` of the
    whole stream.
    """

    def __init__(self, emit: Callable[[str], None]) -> None:
        self._emit = emit
        self._shown = ""
        self._pending = ""
        self.withheld = False

    def feed(self, delta: str) -> None:
        if self.withheld or not delta:
            return
        self._pending += delta
        if _TOOL_CALL_MARKUP.search(self._pending):
            self.withheld = True
            self._pending = ""
            return
        held = _held_from(self._pending)
        if held:
            self._show(self._pending[:held])
            self._pending = self._pending[held:]

    def finish(self) -> None:
        if self.withheld:
            return
        whole = clean_final_answer(self._shown + self._pending)
        self._pending = ""
        if whole is None:
            self.withheld = True
        elif whole.startswith(self._shown):
            self._show(whole[len(self._shown) :])

    def _show(self, text: str) -> None:
        if text:
            self._shown += text
            self._emit(text)
