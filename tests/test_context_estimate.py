"""Context-size estimate: usage-anchored, dimension-based for unsent images.

Everything a model call has already been sent is counted as the provider
reported it (``prompt_tokens`` + the reply's ``completion_tokens``); only the
messages appended since are estimated, and an image among them is estimated
from its pixel dimensions, read from the data URL's header.
"""

from __future__ import annotations

import base64
import math
import struct
import zlib
from unittest.mock import patch

import pytest

from agentic.agent import compaction
from agentic.agent.compaction import (
    UsageAnchor,
    anchored_token_count,
    estimate_token_count,
    usage_anchor,
)

# --- Image fixtures ---------------------------------------------------------


def _png(width: int, height: int) -> bytes:
    ihdr = struct.pack(">II", width, height) + bytes([8, 6, 0, 0, 0])
    crc = struct.pack(">I", zlib.crc32(b"IHDR" + ihdr))
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + ihdr + crc


def _gif(width: int, height: int) -> bytes:
    return b"GIF89a" + struct.pack("<HH", width, height) + b"\x00\x00\x00"


def _webp_vp8(width: int, height: int) -> bytes:
    body = b"\x00\x00\x00" + b"\x9d\x01\x2a" + struct.pack("<HH", width, height)
    return (
        b"RIFF"
        + struct.pack("<I", 4 + 8 + len(body))
        + b"WEBP"
        + b"VP8 "
        + struct.pack("<I", len(body))
        + body
    )


def _webp_vp8l(width: int, height: int) -> bytes:
    bits = (width - 1) | ((height - 1) << 14)
    body = b"\x2f" + struct.pack("<I", bits)
    return (
        b"RIFF"
        + struct.pack("<I", 4 + 8 + len(body))
        + b"WEBP"
        + b"VP8L"
        + struct.pack("<I", len(body))
        + body
    )


def _webp_vp8x(width: int, height: int) -> bytes:
    body = (
        b"\x00\x00\x00\x00"
        + (width - 1).to_bytes(3, "little")
        + (height - 1).to_bytes(3, "little")
    )
    return (
        b"RIFF"
        + struct.pack("<I", 4 + 8 + len(body))
        + b"WEBP"
        + b"VP8X"
        + struct.pack("<I", len(body))
        + body
    )


def _segment(marker: int, payload: bytes) -> bytes:
    return bytes([0xFF, marker]) + struct.pack(">H", len(payload) + 2) + payload


def _jpeg(width: int, height: int, app1_segments: int = 0) -> bytes:
    """A JPEG header: SOI, APP0, ``app1_segments`` x ~64 KB APP1 (EXIF-like)
    segments, DQT, SOF0 carrying the dimensions, then SOS."""
    out = b"\xff\xd8"
    out += _segment(0xE0, b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00")
    for _ in range(app1_segments):
        out += _segment(0xE1, b"Exif\x00\x00" + b"\x00" * 65_000)
    out += _segment(0xDB, b"\x00" + bytes(64))
    sof = b"\x08" + struct.pack(">HH", height, width) + b"\x03" + bytes(9)
    out += _segment(0xC0, sof)
    out += _segment(0xDA, b"\x03" + bytes(9))
    return out


def _data_url(raw: bytes, mime: str = "image/png", filler: int = 0) -> str:
    # Filler stands in for the compressed image data after the header.
    return f"data:{mime};base64," + base64.b64encode(raw + b"\x00" * filler).decode()


def _block(url: str) -> dict:
    return {"type": "image_url", "image_url": {"url": url}}


# --- Dimensions -------------------------------------------------------------


class TestImageDimensions:
    @pytest.mark.parametrize(
        ("raw", "mime"),
        [
            (_png(1240, 1754), "image/png"),
            (_gif(1240, 1754), "image/gif"),
            (_webp_vp8(1240, 1754), "image/webp"),
            (_webp_vp8l(1240, 1754), "image/webp"),
            (_webp_vp8x(1240, 1754), "image/webp"),
            (_jpeg(1240, 1754), "image/jpeg"),
        ],
        ids=["png", "gif", "webp-vp8", "webp-vp8l", "webp-vp8x", "jpeg"],
    )
    def test_reads_width_and_height(self, raw, mime):
        url = _data_url(raw, mime, filler=300_000)
        assert compaction._image_dimensions(url) == (1240, 1754)

    def test_jpeg_with_a_large_exif_segment_before_sof(self):
        # ~260 KB of APP1 metadata before the frame header.
        url = _data_url(_jpeg(2480, 3508, app1_segments=4), "image/jpeg", 500_000)
        assert compaction._image_dimensions(url) == (2480, 3508)

    def test_jpeg_whose_sof_is_past_the_scan_cap_is_unreadable(self):
        segments = compaction._JPEG_SCAN_LIMIT // 65_000 + 2
        url = _data_url(_jpeg(800, 600, app1_segments=segments), "image/jpeg")
        assert compaction._image_dimensions(url) is None

    @pytest.mark.parametrize(
        "url",
        [
            _data_url(_png(800, 600)[:12]),  # truncated header
            _data_url(b"\xff\xd8\xff\xe0\x00"),  # truncated JPEG
            _data_url(b"hello, world", "text/plain"),  # not an image
            "data:image/svg+xml,<svg width='10' height='10'/>",  # not base64
            "data:image/png;base64,!!!not-base64!!!",
            "https://example.test/page.png",  # remote
            "",
        ],
        ids=[
            "truncated-png",
            "truncated-jpeg",
            "non-image",
            "not-base64",
            "corrupt-base64",
            "remote",
            "empty",
        ],
    )
    def test_unreadable_headers_give_none(self, url):
        assert compaction._image_dimensions(url) is None

    def test_only_the_header_is_decoded_for_a_large_png(self):
        url = _data_url(_png(1240, 1754), filler=6_000_000)
        decoded: list[int] = []
        real = base64.b64decode

        def spy(s, *args, **kwargs):
            decoded.append(len(s))
            return real(s, *args, **kwargs)

        with patch.object(compaction.base64, "b64decode", side_effect=spy):
            assert compaction._image_dimensions(url) == (1240, 1754)
        assert max(decoded) <= 64

    def test_jpeg_scan_is_bounded(self):
        url = _data_url(_jpeg(800, 600, app1_segments=2), "image/jpeg", 6_000_000)
        decoded: list[int] = []
        real = base64.b64decode

        def spy(s, *args, **kwargs):
            decoded.append(len(s))
            return real(s, *args, **kwargs)

        with patch.object(compaction.base64, "b64decode", side_effect=spy):
            assert compaction._image_dimensions(url) == (800, 600)
        # Far less than the 8 MB payload, and never past the scan cap.
        assert max(decoded) <= compaction._JPEG_SCAN_LIMIT * 4 // 3 + 4


class TestImageTokensFromDimensions:
    def test_tokens_follow_pixel_area(self):
        url = _data_url(_png(1000, 750), filler=10_000)
        msgs = [{"role": "user", "content": [_block(url)]}]
        assert estimate_token_count(msgs) == 1_000

    def test_page_image(self):
        url = _data_url(_png(1240, 1754), filler=10_000)
        msgs = [{"role": "user", "content": [_block(url)]}]
        assert estimate_token_count(msgs) == math.ceil(1240 * 1754 / 750)

    def test_huge_image_is_capped_at_the_ceiling(self):
        url = _data_url(_png(10_000, 10_000))
        msgs = [{"role": "user", "content": [_block(url)]}]
        assert estimate_token_count(msgs) == compaction.IMAGE_TOKEN_CEILING

    def test_tiny_image_is_raised_to_the_floor(self):
        url = _data_url(_png(16, 16))
        msgs = [{"role": "user", "content": [_block(url)]}]
        assert estimate_token_count(msgs) == compaction.IMAGE_TOKEN_FLOOR

    def test_unreadable_image_falls_back_to_the_constant(self):
        for url in ("https://example.test/a.png", _data_url(b"garbage" * 100)):
            msgs = [{"role": "user", "content": [_block(url)]}]
            assert estimate_token_count(msgs) == compaction.IMAGE_TOKEN_ESTIMATE

    def test_bounds_are_ordered_and_documented(self):
        assert (
            compaction.IMAGE_TOKEN_FLOOR
            < compaction.IMAGE_TOKEN_ESTIMATE
            <= compaction.IMAGE_TOKEN_CEILING
        )


# --- Usage anchor -----------------------------------------------------------

_SENT = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "What do the contracts say about liability?"},
]
_REPLY = {
    "role": "assistant",
    "content": None,
    "tool_calls": [
        {
            "id": "c1",
            "type": "function",
            "function": {"name": "search", "arguments": '{"q": "liability"}'},
        }
    ],
}
_DELTA = [
    {"role": "tool", "tool_call_id": "c1", "content": "clause 7.2 " * 200},
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "Here are the retrieved images:"},
            _block(_data_url(_png(1240, 1754), filler=300_000)),
        ],
    },
]
_MODEL = "anthropic/claude-haiku-4-5"


def _anchor(prompt=52_000, completion=40, model=_MODEL):
    return usage_anchor(
        _SENT,
        {"prompt_tokens": prompt, "completion_tokens": completion},
        model,
    )


class TestUsageAnchor:
    def test_anchored_count_is_reported_usage_plus_the_delta_estimate(self):
        history = _SENT + [_REPLY] + _DELTA
        expected = 52_000 + 40 + estimate_token_count(_DELTA)
        assert anchored_token_count(history, _anchor(), _MODEL) == expected

    def test_nothing_appended_since_the_reply(self):
        assert anchored_token_count(_SENT + [_REPLY], _anchor(), _MODEL) == 52_040

    def test_matches_a_normalized_copy_of_the_same_request(self):
        # The loop rebuilds message dicts every step; what counts is what the
        # provider sees, not object identity or bookkeeping keys.
        history = [dict(m, _injected=False) for m in _SENT] + [_REPLY] + _DELTA
        assert anchored_token_count(history, _anchor(), _MODEL) == (
            52_040 + estimate_token_count(_DELTA)
        )

    @pytest.mark.parametrize("usage", [None, {}, {"prompt_tokens": 0}])
    def test_no_usage_means_no_anchor(self, usage):
        assert usage_anchor(_SENT, usage, _MODEL) is None
        history = _SENT + [_REPLY] + _DELTA
        assert anchored_token_count(history, None, _MODEL) == estimate_token_count(
            history
        )

    def test_dropped_after_a_model_change(self):
        history = _SENT + [_REPLY] + _DELTA
        assert anchored_token_count(
            history, _anchor(), "openai/gpt-4o"
        ) == estimate_token_count(history)

    def test_dropped_after_compaction(self):
        compacted = [
            _SENT[0],
            _SENT[1],
            {"role": "user", "content": "summary of the searches"},
            {"role": "user", "content": compaction.CONTINUATION_NUDGE},
        ]
        assert anchored_token_count(compacted, _anchor(), _MODEL) == (
            estimate_token_count(compacted)
        )

    def test_dropped_after_truncation(self):
        history = (
            _SENT
            + [{"role": "assistant", "content": "x" * 40_000}]
            + [{"role": "user", "content": "go on"}]
        )
        anchor = usage_anchor(
            history[:-1], {"prompt_tokens": 11_000, "completion_tokens": 5}, _MODEL
        )
        truncated = compaction.truncate_messages(
            history + [_REPLY], 2_000, task_message=_SENT[1]
        )
        assert truncated is not history
        assert anchored_token_count(truncated, anchor, _MODEL) == (
            estimate_token_count(truncated)
        )

    def test_follows_the_byte_guard_rewriting_the_sent_prefix(self):
        # The guard replaced an image that was sent. The history still lines
        # up with the request, so the reported count stays in force, less the
        # least the replaced image can have cost (the documented floor), plus
        # the placeholder.
        old_image = {
            "role": "user",
            "content": [_block(_data_url(_png(800, 600), filler=600_000))],
        }
        sent = _SENT + [{"role": "assistant", "content": "looking"}, old_image]
        anchor = usage_anchor(
            sent, {"prompt_tokens": 9_000, "completion_tokens": 40}, _MODEL
        )
        history = sent + [_REPLY] + _DELTA
        guarded = compaction.limit_inline_image_bytes(
            history, 500_000, task_message=_SENT[1]
        )
        assert guarded is not history  # the old image was replaced
        placeholder = guarded[3]
        assert placeholder != old_image
        expected = (
            9_000
            - compaction.IMAGE_TOKEN_FLOOR
            + estimate_token_count([placeholder])
            + 40
            + estimate_token_count(_DELTA)
        )
        assert anchored_token_count(guarded, anchor, _MODEL) == expected
        assert expected < 9_040 + estimate_token_count(_DELTA)
        # Unchanged by the guard, the same history stays anchored as it was.
        assert anchored_token_count(history, anchor, _MODEL) == (
            9_040 + estimate_token_count(_DELTA)
        )

    def test_follows_pruning_in_both_directions(self):
        result = {"role": "tool", "tool_call_id": "c0", "content": "clause " * 2_000}
        call = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c0",
                    "type": "function",
                    "function": {"name": "search", "arguments": "{}"},
                }
            ],
        }
        full = _SENT + [call, result]
        pruned = compaction.prune_messages(full, keep_last_n_turns=0)
        assert pruned[3]["content"] != result["content"]
        saved = estimate_token_count([result]) - estimate_token_count([pruned[3]])
        assert saved > 3_000

        # Sent in full, pruned now: the count drops by what pruning took out.
        sent_full = usage_anchor(
            full, {"prompt_tokens": 60_000, "completion_tokens": 40}, _MODEL
        )
        assert anchored_token_count(pruned + [_REPLY], sent_full, _MODEL) == (
            60_040 - saved
        )
        # Sent pruned, and the history still holds the full result: the count
        # rises by what is back in the request.
        sent_pruned = usage_anchor(
            pruned, {"prompt_tokens": 56_000, "completion_tokens": 40}, _MODEL
        )
        assert anchored_token_count(full + [_REPLY], sent_pruned, _MODEL) == (
            56_040 + saved
        )

    def test_adjustment_never_takes_off_more_than_the_provider_counted(self):
        # The heuristic prices ten page images at 29,000 tokens; the provider
        # reported 4,000 for the whole request. Replacing nine of them must
        # not drive the count below zero. The amount taken off is the smaller
        # of that share of the reported count and the floor per image.
        images = [
            {
                "role": "user",
                "content": [_block(_data_url(_png(1240, 1754), filler=300_000 + i))],
            }
            for i in range(10)
        ]
        sent = _SENT + images
        anchor = usage_anchor(
            sent, {"prompt_tokens": 4_000, "completion_tokens": 40}, _MODEL
        )
        history = sent + [_REPLY]
        guarded = compaction.limit_inline_image_bytes(
            history, 400_000, task_message=_SENT[1]
        )
        assert sum(m is not g for m, g in zip(history, guarded, strict=True)) == 9
        was = estimate_token_count(images[:9])
        assert was > 4_000
        now = estimate_token_count(guarded[2:11])
        scaled = was * 4_000 // estimate_token_count(sent)
        floor = 9 * compaction.IMAGE_TOKEN_FLOOR
        assert floor < scaled
        expected = 4_000 - floor + now + 40
        counted = anchored_token_count(guarded, anchor, _MODEL)
        assert counted == expected
        assert 40 < counted < 4_040

    def test_dropped_when_a_message_changes_its_place(self):
        # Same length, but a different message sits where one was sent: this
        # is another conversation, not a rewrite in place.
        sent = _SENT + [
            {"role": "assistant", "content": "looking"},
            {"role": "user", "content": "go on"},
        ]
        anchor = usage_anchor(
            sent, {"prompt_tokens": 9_000, "completion_tokens": 40}, _MODEL
        )
        shifted = [
            sent[0],
            sent[1],
            {"role": "tool", "tool_call_id": "c9", "content": "result"},
            sent[3],
            _REPLY,
        ]
        assert anchored_token_count(shifted, anchor, _MODEL) == (
            estimate_token_count(shifted)
        )

    @pytest.mark.parametrize(
        "usage",
        [
            {"prompt_tokens": 52_000},
            {"prompt_tokens": 52_000, "completion_tokens": None},
            {"prompt_tokens": 52_000, "completion_tokens": 0},
        ],
    )
    def test_missing_completion_tokens_estimates_the_reply(self, usage):
        # A provider that reports the prompt but not the completion: the reply
        # is in the history and costs tokens, so it is estimated, not counted
        # as nothing.
        anchor = usage_anchor(_SENT, usage, _MODEL)
        assert anchor is not None
        assert anchor.completion_tokens is None
        reply = {"role": "assistant", "content": "y" * 4_000}
        history = _SENT + [reply] + _DELTA
        assert estimate_token_count([reply]) == 1_000
        assert anchored_token_count(history, anchor, _MODEL) == (
            52_000 + 1_000 + estimate_token_count(_DELTA)
        )

    def test_token_count_uses_the_estimator_it_is_given(self):
        anchor = _anchor()
        history = _SENT + [_REPLY] + _DELTA
        assert anchor.token_count(history, _MODEL, lambda messages: 7) == 52_047
        assert anchor.token_count(history, "openai/gpt-4o") is None

    def test_dropped_when_the_reply_is_missing(self):
        history = _SENT + _DELTA  # no assistant message where the reply goes
        assert anchored_token_count(history, _anchor(), _MODEL) == (
            estimate_token_count(history)
        )

    def test_dropped_when_history_is_shorter_than_the_request(self):
        assert anchored_token_count(_SENT[:1], _anchor(), _MODEL) == (
            estimate_token_count(_SENT[:1])
        )

    def test_anchor_is_immutable(self):
        anchor = _anchor()
        assert isinstance(anchor, UsageAnchor)
        with pytest.raises(AttributeError):
            anchor.prompt_tokens = 1  # type: ignore[misc]


class TestReplacedImageNeverUndercounts:
    def test_a_replaced_image_priced_below_its_estimate_does_not_undercount(self):
        # A large page the provider downscaled: estimated at 2,901 tokens,
        # charged 765. The adjustment must not subtract the estimate, or the
        # count falls below what was sent.
        page = {
            "role": "user",
            "content": [_block(_data_url(_png(1240, 1754), filler=300_000))],
        }
        text = {"role": "user", "content": "word " * 100_000 + "end"}
        sent = _SENT + [text, {"role": "assistant", "content": "x"}, page]
        charged_for_page = 765
        prompt = 40 + estimate_token_count([text]) + charged_for_page
        anchor = usage_anchor(
            sent, {"prompt_tokens": prompt, "completion_tokens": 40}, _MODEL
        )
        newest = {"role": "user", "content": "and now?"}
        history = sent + [_REPLY, newest]
        guarded = compaction.limit_inline_image_bytes(
            history, 200_000, task_message=_SENT[1]
        )
        assert guarded is not history
        assert estimate_token_count([page]) > 2_000
        placeholder_tokens = estimate_token_count([guarded[len(sent) - 1]])
        true_now = (
            prompt
            - charged_for_page
            + placeholder_tokens
            + 40
            + estimate_token_count([newest])
        )
        assert anchored_token_count(guarded, anchor, _MODEL) >= true_now


def test_image_placeholder_is_true_for_both_removal_reasons():
    # Images are removed for their bytes and for their count.
    text = compaction.IMAGE_REMOVED_PLACEHOLDER
    assert "size limit" not in text
    assert "limits" in text
