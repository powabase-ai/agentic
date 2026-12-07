"""Chat-template markup in a model's final answer.

A provider is meant to consume a model's chat-template tokens. Two kinds can
still reach the answer text:

- an end-of-turn token at the very end (``<|im_end|>``, ``<|end|>``,
  ``<|eot_id|>``, ...): the answer before it is complete, and the token is
  stripped;
- tool-call markup: the model wrote a tool call as text that the provider
  did not parse. That text is not an answer, and is withheld. It counts
  where it starts the answer or starts a line (after optional spaces),
  outside a Markdown code fence (``<|tool_call_begin|>``,
  ``<|python_tag|>``, ``[TOOL_CALLS]``, ...); and, anywhere outside a code
  fence or code span, a complete Kimi call: a call section
  (``<|tool_calls_section_begin|>`` then ``<|tool_call_begin|>``) or
  ``<|open|>name<|sep|>``. Those two are how Kimi writes a call right after
  its prose, on the same line.

Markup anywhere else is left alone, so an answer that quotes it ships as
written: a single token in prose ("GLM wraps calls in <tool_call> tags."),
anything in a code span or a fenced code block. So is any other
``<|word|>`` ("GPT-2 ends a document with ``<|endoftext|>``."). For the
inline Kimi forms, a code span is counted from an opening backtick run to
the same run on the same line, or to the end of the line when it is never
closed.

``clean_final_answer`` is the rule, public so a host or an app can apply the
same one to text it holds. The agent applies it to every final answer, on
every entry point (``run``, ``arun``, ``stream``, ``astream``), and
``StreamingAnswerFilter`` applies it to streamed content deltas, so what a
stream shows and what the run returns agree.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Callable

__all__ = ["clean_final_answer"]

# DeepSeek spells its tokens with a full-width bar (U+FF5C) and U+2581 for
# the spaces: <｜tool▁calls▁begin｜>, <｜end▁of▁sentence｜>.
_FW = "｜"
_SP = "▁"

# End-of-turn tokens, stripped when nothing but whitespace and other such
# tokens follows them.
_END_OF_TURN_TOKENS = (
    *(
        f"<|{name}|>"
        for name in (
            "im_end",
            "end",
            "eot_id",
            "eom_id",
            "endoftext",
            "end_of_text",
            "end_of_turn",
            "eos",
        )
    ),
    f"<{_FW}end{_SP}of{_SP}sentence{_FW}>",
)
_END_OF_TURN = re.compile("|".join(re.escape(t) for t in _END_OF_TURN_TOKENS))
_TRAILING_END_OF_TURN = re.compile(rf"(?:(?:{_END_OF_TURN.pattern})\s*)+\Z")
# What a delta can end with that the next one may complete into an
# end-of-turn token.
_END_OF_TURN_PREFIXES = frozenset(
    t[:i] for t in _END_OF_TURN_TOKENS for i in range(1, len(t))
)
_LONGEST_END_OF_TURN = max(len(t) for t in _END_OF_TURN_TOKENS)

# How far a two-part opener (<|open|>, <tool_call>, a harmony header) may be
# from the part that makes it markup. Past that, it is prose.
_TWO_PART_REACH = 256

# Tool-call markup, matched where it starts: at the start of the answer or
# of a line, after optional spaces (``_MARKUP_LINE_INDENT``).
_TOOL_CALL_MARKUP = re.compile(
    "|".join(
        (
            # Kimi's sections and calls (<|tool_calls_section_begin|>,
            # <|tool_call_begin|>, <|tool_call_argument_begin|>, ...) and the
            # generic <|tool_call|>, <|tool-call|>.
            r"<\|tool[_-]call[A-Za-z0-9_-]{0,64}\|>",
            # Kimi K3.1: <|open|>name<|sep|>{...}<|close|>.
            rf"<\|open\|>[\s\S]{{0,{_TWO_PART_REACH}}}?<\|(?:sep|close)\|>",
            # Llama 3's built-in tool call.
            r"<\|python_tag\|>",
            # gpt-oss (harmony): a header addressed to a tool,
            # <|channel|>commentary to=functions.search ..., or <|call|>.
            rf"<\|(?:start|channel)\|>[^\n]{{0,{_TWO_PART_REACH}}}?[^\S\n]to=",
            r"<\|call\|>",
            # GLM: <tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value>.
            rf"<tool_call>(?:(?!</tool_call>)[\s\S]){{0,{_TWO_PART_REACH}}}?<arg_key>",
            # Mistral.
            r"\[TOOL_CALLS\]",
            # DeepSeek: <｜tool▁calls▁begin｜>, <｜tool▁call▁begin｜>,
            # <｜tool▁sep｜>, ...
            rf"<{_FW}tool{_SP}[^{_FW}<>]{{1,40}}{_FW}>",
        )
    )
)
_MARKUP_LINE_INDENT = re.compile(r"[^\S\n]*")


# ----- where markup may start: line starts outside code fences -----

_FENCE_OPEN = re.compile(r" {0,3}(`{3,}|~{3,})")


class _FenceTracker:
    """Whether the next line starts inside a Markdown code fence (a line of
    three or more backticks or tildes, indented at most three spaces, up to
    a line of at least as many of the same character and nothing else).

    Fed one line at a time, in pieces, so a long line costs no more than its
    length: only the fence run and whether anything follows it are kept."""

    def __init__(self) -> None:
        self.in_fence = False
        self._fence_char = ""
        self._fence_len = 0
        self._line_start()

    def _line_start(self) -> None:
        self._head = ""  # the line up to the end of its fence run
        self._decided = False  # head complete (or the line is no fence)
        self._run: tuple[str, int] | None = None
        self._after_backtick = False
        self._after_text = False

    def feed(self, piece: str) -> None:
        """More of the current line (no newline)."""
        if not self._decided:
            self._head += piece
            match = _FENCE_OPEN.match(self._head)
            if match is None:
                if not _could_open_fence(self._head):
                    self._decided = True
                return
            if match.end() == len(self._head):
                return  # the run may go on
            self._decided = True
            self._run = (match.group(1)[0], len(match.group(1)))
            piece = self._head[match.end() :]
        if self._run is not None and piece:
            self._after_backtick = self._after_backtick or "`" in piece
            self._after_text = self._after_text or bool(piece.strip())

    def end_line(self) -> None:
        """The current line ended: update the fence state for the next."""
        if not self._decided:
            match = _FENCE_OPEN.match(self._head)
            if match is not None:
                self._run = (match.group(1)[0], len(match.group(1)))
        if self._run is not None:
            char, length = self._run
            if not self.in_fence:
                # A backtick fence's info string may not hold a backtick.
                if not (char == "`" and self._after_backtick):
                    self.in_fence = True
                    self._fence_char, self._fence_len = char, length
            elif (
                char == self._fence_char
                and length >= self._fence_len
                and not self._after_text
            ):
                self.in_fence = False
        self._line_start()


def _could_open_fence(head: str) -> bool:
    """Whether a line beginning ``head`` may still be a fence line."""
    stripped = head.lstrip(" ")
    if len(head) - len(stripped) > 3:
        return False
    return not stripped or (
        stripped[0] in "`~" and stripped == stripped[0] * len(stripped)
    )


# A complete Kimi call, withheld anywhere outside code: a call section,
# <|tool_calls_section_begin|><|tool_call_begin|>..., and the K3.1 form
# <|open|>name<|sep|> (a name with no space before it and no tag in it, so
# prose naming the two tokens, "<|open|> and <|sep|>", stays prose).
_INLINE_OPENERS = ("<|tool_calls_section_begin|>", "<|open|>")
_INLINE_MARKUP = re.compile(
    r"<\|tool_calls_section_begin\|>\s{0,64}<\|tool_call_begin\|>"
    r"|<\|open\|>[^\s<>|][^<>\n|]{0,63}<\|sep\|>"
)
# What the code-span and line tracking reads: backtick runs, line breaks,
# and the inline openers.
_INLINE_TOKEN = re.compile(r"`+|\n|" + "|".join(re.escape(o) for o in _INLINE_OPENERS))


class _InlineScanner:
    """Finds the inline openers that are outside code, reading the text
    once: a backtick run opens a code span on its line and the same run
    closes it; a line in a code fence (``line_fences``: one entry per line
    break, whether the line after it is in a fence) holds no markup."""

    def __init__(self) -> None:
        self.pos = 0  # where to read on
        self._span = 0  # the length of the open code span's run, 0: none
        self._in_fence = False

    def scan(
        self, buf: str, base: int, line_fences: deque[bool], *, final: bool
    ) -> list[int]:
        """The openers outside code in ``buf`` (the text from offset
        ``base``) from ``pos`` on, as offsets. Unless ``final``, a backtick
        run at the end is left for the next call (it may go on)."""
        end = base + len(buf)
        found = []
        for token in _INLINE_TOKEN.finditer(buf, max(self.pos, base) - base):
            text = token.group()
            if text[0] == "`":
                if token.end() == len(buf) and not final:
                    self.pos = base + token.start()
                    return found
                if not self._span:
                    self._span = len(text)
                elif self._span == len(text):
                    self._span = 0
            elif text == "\n":
                self._span = 0
                self._in_fence = line_fences.popleft()
            elif not self._span and not self._in_fence:
                found.append(base + token.start())
            self.pos = base + token.end()
        # An opener cut off at the end is read again with the next text.
        self.pos = max(self.pos, end - max(len(o) for o in _INLINE_OPENERS) + 1)
        return found


def _inline_markup(text: str) -> bool:
    """Whether a complete Kimi call appears outside code."""
    fences = _FenceTracker()
    line_fences: deque[bool] = deque()
    line_start = 0
    while (newline := text.find("\n", line_start)) >= 0:
        fences.feed(text[line_start:newline])
        fences.end_line()
        line_fences.append(fences.in_fence)
        line_start = newline + 1
    found = _InlineScanner().scan(text, 0, line_fences, final=True)
    return any(_INLINE_MARKUP.match(text, start) for start in found)


def _markup_at_line_starts(text: str) -> bool:
    """Whether tool-call markup starts the text or a line of it, outside a
    code fence."""
    fences = _FenceTracker()
    line_start = 0
    while True:
        newline = text.find("\n", line_start)
        line_end = len(text) if newline < 0 else newline
        if not fences.in_fence:
            start = _MARKUP_LINE_INDENT.match(text, line_start).end()
            if _TOOL_CALL_MARKUP.match(text, start):
                return True
        if newline < 0:
            return False
        fences.feed(text[line_start:line_end])
        fences.end_line()
        line_start = newline + 1


def clean_final_answer(text: str | None) -> str | None:
    """``text`` as a final answer may be shown: None when it holds a tool
    call the model wrote as text: tool-call markup that starts it or starts
    one of its lines (after optional spaces, outside a Markdown code fence),
    or a complete Kimi call (``<|tool_calls_section_begin|>`` then
    ``<|tool_call_begin|>``, or ``<|open|>name<|sep|>``) anywhere outside a
    code fence or code span. Else ``text`` without the end-of-turn tokens it
    ends with (``<|im_end|>``, ``<|end|>``, ``<|eot_id|>``, ...); whitespace
    before the first of those tokens is kept. Any other text, including a
    single token quoted in prose, markup in code and a ``<|word|>`` in
    prose, is returned as it is. None stays None."""
    if text is None:
        return None
    if _markup_at_line_starts(text) or _inline_markup(text):
        return None
    return _TRAILING_END_OF_TURN.sub("", text)


# ----- streaming -----

# Literal starts of tool-call markup: text at a line start that is a proper
# prefix of one of these may still become markup.
_MARKUP_OPENERS = (
    "<|tool_call",
    "<|tool-call",
    "<|open|>",
    "<|python_tag|>",
    "<|start|>",
    "<|channel|>",
    "<|call|>",
    "<tool_call>",
    "[TOOL_CALLS]",
    f"<{_FW}tool{_SP}",
)
_PARTIAL_BAR_TOOL_CALL = re.compile(r"<\|tool[_-]call[A-Za-z0-9_-]{0,64}\|?\Z")
_PARTIAL_DEEPSEEK_TOOL = re.compile(rf"<{_FW}tool{_SP}[^{_FW}<>]{{0,40}}{_FW}?\Z")
# Two-part openers: (opener, longest closing part, text that rules the
# markup out once it follows the opener without a match).
_TWO_PART = (
    ("<|open|>", len("<|close|>"), None),
    ("<|start|>", len(" to="), "\n"),
    ("<|channel|>", len(" to="), "\n"),
    ("<tool_call>", len("<arg_key>"), "</tool_call>"),
)
# No candidate is undecided once this much text follows its start.
_CANDIDATE_REACH = max(len(o) for o, _, _ in _TWO_PART) + _TWO_PART_REACH + 16


def _proper_prefixes(literal: str) -> str:
    return "(?:" + "|".join(re.escape(literal[:i]) for i in range(len(literal))) + ")"


# An inline opener that may still become _INLINE_MARKUP.
_INLINE_PARTIAL = re.compile(
    r"<\|tool_calls_section_begin\|>\s{0,64}"
    + _proper_prefixes("<|tool_call_begin|>")
    + r"\Z|<\|open\|>(?:[^\s<>|][^<>\n|]{0,63}"
    + _proper_prefixes("<|sep|>")
    + r")?\Z"
)
# No inline candidate is undecided once this much text follows its start.
_INLINE_REACH = 128
# What a delta can end with that the next one may complete into an
# end-of-turn token or an inline opener: held until it does or does not.
_TAIL_PREFIXES = _END_OF_TURN_PREFIXES | frozenset(
    o[:i] for o in _INLINE_OPENERS for i in range(1, len(o))
)
_LONGEST_TAIL = max(len(p) for p in _TAIL_PREFIXES)


def _may_become_markup(tail: str) -> bool:
    """Whether text at a line start that is ``tail`` so far, and does not
    match ``_TOOL_CALL_MARKUP`` yet, can still turn into markup as more text
    arrives."""
    if any(o.startswith(tail) and o != tail for o in _MARKUP_OPENERS):
        return True
    if _PARTIAL_BAR_TOOL_CALL.match(tail) or _PARTIAL_DEEPSEEK_TOOL.match(tail):
        return True
    for opener, closing, ruled_out in _TWO_PART:
        if tail.startswith(opener):
            rest = tail[len(opener) :]
            if ruled_out is not None and ruled_out in rest:
                return False
            return len(rest) < _TWO_PART_REACH + closing
    return False


class StreamingAnswerFilter:
    """``clean_final_answer`` applied to a stream of content deltas.

    ``feed`` each delta; ``finish`` when the stream ends. ``emit`` receives
    the text that may be shown. Text that may turn out to be markup is held
    until a later delta resolves it: an end-of-turn token or inline opener
    cut off at the end of a delta, a backtick run at the end, end-of-turn
    tokens with nothing after them yet, the start of a line that may still
    become tool-call markup (a two-part opener such as ``<tool_call>`` for at
    most ``_TWO_PART_REACH`` characters), and an inline Kimi opener that may
    still become a complete call (at most ``_INLINE_REACH``). Once
    tool-call markup appears nothing more is emitted, so the markup itself is
    never shown. Text before it may have been, and the host withdraws it when
    the run reports the answer withheld.

    Each delta is scanned once, so the work grows with the length of the
    answer, not with its square. Without markup, the emitted text is exactly
    ``clean_final_answer`` of the whole stream.
    """

    def __init__(self, emit: Callable[[str], None]) -> None:
        self._emit = emit
        self.withheld = False
        self._parts: list[str] = []
        # The text not shown yet. It starts at offset _base of the answer,
        # which is also how much of the answer has been shown.
        self._buf = ""
        self._base = 0
        self._end = 0
        self._fences = _FenceTracker()
        # Line starts outside a fence that may still become markup:
        # [where to read on (past the spaces read so far), where the line's
        # text starts (None while only spaces have arrived)].
        self._candidates: deque[list[int | None]] = deque([[0, None]])
        # Inline Kimi openers outside code that may still become a call.
        self._inline = _InlineScanner()
        self._line_fences: deque[bool] = deque()
        self._inline_candidates: deque[int] = deque()
        # The trailing run of end-of-turn tokens and whitespace, if any.
        self._run_start: int | None = None
        self._run_pos = 0
        self._search_from = 0

    def feed(self, delta: str) -> None:
        if self.withheld or not delta:
            return
        start = self._end
        self._parts.append(delta)
        self._buf += delta
        self._end += len(delta)
        self._track_lines(delta, start)
        if self._check_candidates() or self._check_inline():
            self.withheld = True
            self._buf = ""
            self._candidates.clear()
            self._inline_candidates.clear()
            return
        self._track_end_of_turn()
        held = self._end - self._partial_tail()
        if self._run_start is not None:
            held = min(held, self._run_start)
        if self._candidates and self._candidates[0][1] is not None:
            held = min(held, self._candidates[0][1])
        if self._inline_candidates:
            held = min(held, self._inline_candidates[0])
        if held > self._base:
            self._show(held)

    def finish(self) -> None:
        if self.withheld:
            return
        whole = "".join(self._parts)
        cleaned = clean_final_answer(whole)
        if cleaned is None:
            self.withheld = True
        elif len(cleaned) > self._base:
            self._emit(cleaned[self._base :])
            self._base = len(cleaned)
        self._buf = ""
        self._parts = []

    def _show(self, upto: int) -> None:
        text = self._buf[: upto - self._base]
        self._buf = self._buf[upto - self._base :]
        self._base = upto
        self._emit(text)

    def _track_lines(self, delta: str, start: int) -> None:
        """Feed the fence tracker and open a candidate at each new line."""
        pos = 0
        while True:
            newline = delta.find("\n", pos)
            if newline < 0:
                self._fences.feed(delta[pos:])
                return
            self._fences.feed(delta[pos:newline])
            self._fences.end_line()
            self._line_fences.append(self._fences.in_fence)
            if not self._fences.in_fence:
                self._candidates.append([start + newline + 1, None])
            pos = newline + 1

    def _check_candidates(self) -> bool:
        """Resolve the candidates in order, up to the first that is still
        open (the text after it is held, so the ones behind it can wait);
        True on markup."""
        candidates = self._candidates
        while candidates:
            candidate = candidates[0]
            read_from, text_start = candidate
            if text_start is None:
                indent = _MARKUP_LINE_INDENT.match(self._buf, read_from - self._base)
                if indent.end() == len(self._buf):
                    # Only spaces so far; they may be shown.
                    candidate[0] = self._end
                    return False
                text_start = candidate[1] = self._base + indent.end()
            offset = text_start - self._base
            window = self._buf[offset : offset + _CANDIDATE_REACH]
            if _TOOL_CALL_MARKUP.match(window):
                return True
            if len(window) < _CANDIDATE_REACH and _may_become_markup(window):
                return False
            candidates.popleft()
        return False

    def _check_inline(self) -> bool:
        """Find the new inline openers and resolve them in order, up to the
        first still open; True on a complete Kimi call."""
        self._inline_candidates.extend(
            self._inline.scan(self._buf, self._base, self._line_fences, final=False)
        )
        candidates = self._inline_candidates
        while candidates:
            offset = candidates[0] - self._base
            window = self._buf[offset : offset + _INLINE_REACH]
            if _INLINE_MARKUP.match(window):
                return True
            if len(window) < _INLINE_REACH and _INLINE_PARTIAL.match(window):
                return False
            candidates.popleft()
        return False

    def _track_end_of_turn(self) -> None:
        """Keep ``_run_start`` at the start of the trailing run of
        end-of-turn tokens and whitespace (None without one), reading each
        character about once."""
        buf, base, end = self._buf, self._base, self._end
        while True:
            if self._run_start is not None:
                pos = self._run_pos
                while pos < end:
                    match = _END_OF_TURN.match(buf, pos - base) or _SPACE.match(
                        buf, pos - base
                    )
                    if match is None:
                        break
                    pos = base + match.end()
                self._run_pos = pos
                if pos == end or buf[pos - base :] in _END_OF_TURN_PREFIXES:
                    return  # the run reaches the end (or may still)
                self._run_start = None
                self._search_from = pos
            found = _END_OF_TURN.search(buf, max(self._search_from, base) - base)
            if found is None:
                self._search_from = max(
                    self._search_from, end - _LONGEST_END_OF_TURN + 1
                )
                return
            self._run_start = self._run_pos = base + found.start()

    def _partial_tail(self) -> int:
        """The length of the end of the text not shown yet that the next
        delta may complete: an end-of-turn token or inline opener cut off,
        or a backtick run, which may go on (0 when there is none)."""
        backticks = len(self._buf) - len(self._buf.rstrip("`"))
        for size in range(min(_LONGEST_TAIL, len(self._buf)), 0, -1):
            if self._buf[-size:] in _TAIL_PREFIXES:
                return max(size, backticks)
        return backticks


_SPACE = re.compile(r"\s+")
