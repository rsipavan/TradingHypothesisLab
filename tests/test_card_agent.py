"""Tests for the verdict-card renderer and the issue-agent helpers (no network)."""
from __future__ import annotations

import json
from pathlib import Path

from trading_hypothesis_lab.agent import MARKER, build_failure_reply, build_reply, find_youtube_urls
from trading_hypothesis_lab.card import H, W, render_card

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _report(name: str) -> dict:
    return json.loads((EXAMPLES / name / "report.json").read_text(encoding="utf-8"))


def test_find_youtube_urls_variants():
    text = (
        "try https://www.youtube.com/watch?v=dQw4w9WgXcQ and https://youtu.be/abc123XYZ_- "
        "and https://youtube.com/shorts/abc123XYZ_- plus a duplicate https://youtu.be/abc123XYZ_- "
        "and not a video https://example.com/watch?v=1"
    )
    urls = find_youtube_urls(text)
    assert urls == ["https://www.youtube.com/watch?v=dQw4w9WgXcQ", "https://youtu.be/abc123XYZ_-", "https://youtube.com/shorts/abc123XYZ_-"]


def test_find_youtube_urls_strips_trailing_punctuation():
    assert find_youtube_urls("watch this: https://youtu.be/abc123XYZ_-).") == ["https://youtu.be/abc123XYZ_-"]


def test_render_card_all_verdicts():
    for name in ("06_orb_pine_strategy_backtest", "08_spy_200sma_support_holds", "01_rsi_bollinger_tested_2025"):
        img = render_card(_report(name))
        assert img.size == (W, H)


def test_build_reply_contains_verdict_claim_and_card():
    report = _report("06_orb_pine_strategy_backtest")
    body = build_reply(report, "someone", "https://raw.githubusercontent.com/o/r/master/verdicts/x.png", "o/r")
    assert body.startswith(MARKER)
    assert "FAILS" in body and "66 trades" in body
    assert "![verdict card]" in body and "@someone" in body
    assert "not LLM-judged" in body


def test_build_reply_untestable():
    report = _report("03_rsi_divergence_xauusd")
    body = build_reply(report, "someone", None, "o/r")
    assert "UNTESTABLE" in body
    assert "![verdict card]" not in body


def test_build_failure_reply():
    body = build_failure_reply("https://youtu.be/abc123XYZ_-", "someone", "no transcript", "o/r")
    assert body.startswith(MARKER)
    assert "Could not process" in body and "no transcript" in body


def test_subtitle_fallback_parsers(tmp_path):
    """yt-dlp fallback: json3 and VTT subtitle files flatten to clean text."""
    from trading_hypothesis_lab.transcript import _text_from_subtitle_dir

    (tmp_path / "abc.json3").write_text(
        '{"events":[{"segs":[{"utf8":"buy when price closes "}]},{"segs":[{"utf8":"above the range[Music]"}]}]}',
        encoding="utf-8",
    )
    (tmp_path / "abc.vtt").write_text(
        "WEBVTT\nKind: captions\n\n00:00:01.000 --> 00:00:02.000\n<00:00:01.000><c>set stop</c> at the low\n",
        encoding="utf-8",
    )
    text = _text_from_subtitle_dir(str(tmp_path))
    assert "buy when price closes" in text
    assert "set stop" in text.replace("  ", " ") or "set stop" in text
    assert "-->" not in text and "WEBVTT" not in text
