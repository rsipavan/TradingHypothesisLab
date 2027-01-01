"""Verdict cards — turn a report.json into a shareable PNG.

Usage:
    python -m trading_hypothesis_lab.card runs/<run_id>/report.json
    python -m trading_hypothesis_lab.card runs/<run_id>/report.json -o card.png

The card is the shareable unit of a run: the claim, the verdict, and the
numbers the verdict was computed from. It reads only the committed report
shape, so it works on any example under ``examples/`` too.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

W, H = 1280, 460

# GitHub-dark palette, same as the README assets.
BG = "#010409"
PANEL = "#0d1117"
BORDER = "#30363d"
LINE = "#21262d"
TEXT = "#e6edf3"
MUTED = "#8b949e"
DIM = "#6e7681"
ACCENT = "#58a6ff"

VERDICT_STYLE = {
    "holds": ("HOLDS", "#3fb950", "#0f2417", "#238636"),
    "pass": ("HOLDS", "#3fb950", "#0f2417", "#238636"),
    "fails": ("FAILS", "#f85149", "#2a1215", "#da3633"),
    "fail": ("FAILS", "#f85149", "#2a1215", "#da3633"),
    "partial": ("PARTIAL", "#d29922", "#2b2111", "#9e6a03"),
    "untestable": ("UNTESTABLE", "#d29922", "#2b2111", "#9e6a03"),
    "error": ("ERROR", "#8b949e", "#1c2128", "#30363d"),
}

_FONT_DIRS = [
    "C:/Windows/Fonts/",
    "/usr/share/fonts/truetype/dejavu/",
    "/usr/share/fonts/dejavu/",
    "/System/Library/Fonts/Supplemental/",
    "/Library/Fonts/",
]
_UI = [("segoeuib.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf"), ("segoeui.ttf", "DejaVuSans.ttf", "Arial.ttf")]
_MONO = [("consolab.ttf", "DejaVuSansMono-Bold.ttf", "Courier New Bold.ttf"), ("consola.ttf", "DejaVuSansMono.ttf", "Courier New.ttf")]


def _font(styles: tuple[str, ...], size: int):
    from PIL import ImageFont

    for style in styles:
        for d in _FONT_DIRS:
            p = Path(d) / style
            if p.exists():
                return ImageFont.truetype(str(p), size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # very old Pillow
        return ImageFont.load_default()


def _wrap(draw: Any, text: str, font: Any, max_w: int, max_lines: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        trial = (cur + " " + w).strip()
        if draw.textlength(trial, font=font) <= max_w:
            cur = trial
        else:
            if cur:
                lines.append(cur)
            cur = w
            if len(lines) == max_lines:
                break
    if cur and len(lines) < max_lines:
        lines.append(cur)
    if len(lines) == max_lines:
        joined = " ".join(lines)
        rest = " ".join(words)[len(joined):].strip()
        if rest:
            last = lines[-1]
            while last and draw.textlength(last + "…", font=font) > max_w:
                last = last[:-1]
            lines[-1] = last.rstrip() + "…"
    return lines


def _first_validation(report: dict) -> tuple[dict, dict]:
    for finding in report.get("findings") or []:
        for v in finding.get("validations") or []:
            return finding, v
    return {}, {}


def _metrics_line(finding: dict, validation: dict) -> str:
    sb = validation.get("strategy_backtest") or {}
    if sb:
        parts = [f"{sb.get('total_trades')} trades"]
        if sb.get("win_rate") is not None:
            parts.append(f"{sb['win_rate'] * 100:.1f}% win rate")
        if sb.get("profit_factor") is not None:
            parts.append(f"PF {sb['profit_factor']:.2f}")
        if sb.get("net_profit") is not None:
            parts.append(f"net {sb['net_profit']:+,.0f}")
        if sb.get("max_drawdown") is not None:
            parts.append(f"max DD {sb['max_drawdown']:,.0f}")
        return " · ".join(parts)
    if validation.get("occurrences"):
        parts = [f"{validation['occurrences']} occurrences"]
        if validation.get("hit_rate") is not None:
            parts.append(f"hit rate {validation['hit_rate'] * 100:.1f}%")
        return " · ".join(parts)
    return ""


def render_card(report: dict) -> "Image.Image":
    """Render a verdict card for a report dict (see examples/*/report.json)."""
    from PIL import Image, ImageDraw

    verdict = str(report.get("verdict_overall") or "error").lower()
    label, fg, bg, bd = VERDICT_STYLE.get(verdict, VERDICT_STYLE["error"])
    finding, validation = _first_validation(report)
    video = report.get("video") or {}
    summary = report.get("video_summary") or {}

    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    ui_b = lambda s: _font(_UI[0], s)
    ui_r = lambda s: _font(_UI[1], s)
    mono = lambda s, b=False: _font(_MONO[0] if b else _MONO[1], s)

    # window
    d.rounded_rectangle((32, 32, W - 32, H - 32), radius=18, fill=PANEL, outline=BORDER, width=2)
    for i, c in enumerate(("#ff5f56", "#ffbd2e", "#27c93f")):
        d.ellipse((64 + i * 26, 58, 78 + i * 26, 72), fill=c)
    d.text((150, 55), "trading-hypothesis-lab  —  verdict", font=mono(16), fill=MUTED)
    d.line((32, 88, W - 32, 88), fill=LINE, width=1)

    # accent line: what was tested
    bits = []
    if finding.get("instrument"):
        bits.append(str(finding["instrument"]))
    if finding.get("timeframe"):
        bits.append(f"tf {finding['timeframe']}")
    if finding.get("test_type"):
        bits.append(str(finding["test_type"]).replace("_", " "))
    accent = "// " + (" · ".join(bits) if bits else (summary.get("topic") or "video claim"))
    d.text((72, 106), accent[:95], font=mono(18), fill=ACCENT)

    # claim (quote), up to two lines
    claim = " ".join(str(finding.get("statement") or summary.get("topic") or video.get("title") or "No testable claim found").split())
    y = 140
    for line in _wrap(d, claim, ui_b(30), W - 144, 2):
        d.text((72, y), line, font=ui_b(30), fill=TEXT)
        y += 38

    # verdict block
    vy = 240
    d.rounded_rectangle((72, vy, 320, vy + 96), radius=14, fill=bg, outline=bd, width=2)
    tw = d.textlength(label, font=mono(40, True))
    d.text((72 + (248 - tw) / 2, vy + 22), label, font=mono(40, True), fill=fg)

    tx = 350
    reason = str(finding.get("verdict_reason") or report.get("overall_reason") or "").strip()
    d.text((tx, vy + 6), "because", font=mono(14), fill=MUTED)
    ry = vy + 28
    if reason:
        for line in _wrap(d, reason, ui_r(24), W - tx - 72, 2):
            d.text((tx, ry), line, font=ui_r(24), fill=TEXT)
            ry += 31
    metrics = _metrics_line(finding, validation)
    if metrics:
        d.text((tx, vy + 72), metrics, font=mono(18), fill=MUTED)

    # footer
    d.text((72, 366), f"run: {report.get('run_id', '?')}", font=mono(15), fill=DIM)
    url = "github.com/rsipavan/TradingHypothesisLab"
    d.text((W - 72 - d.textlength(url, font=mono(15)), 366), url, font=mono(15), fill=MUTED)

    # disclaimer strip
    note = "Verdict computed in code from measured validation data — not LLM-judged."
    d.text((72, 398), note, font=mono(15), fill=DIM)
    return img


def card_from_report(report: dict, out_path: str | Path) -> Path:
    img = render_card(report)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out, optimize=True)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Render a verdict card PNG from a report.json")
    ap.add_argument("report", help="path to report.json (e.g. runs/<run_id>/report.json or examples/<name>/report.json)")
    ap.add_argument("-o", "--out", help="output PNG path (default: <report dir>/card.png)")
    args = ap.parse_args(argv)
    report_path = Path(args.report)
    if not report_path.exists():
        print(f"[error] report not found: {report_path}", file=sys.stderr)
        return 1
    report = json.loads(report_path.read_text(encoding="utf-8"))
    out = Path(args.out) if args.out else report_path.parent / "card.png"
    path = card_from_report(report, out)
    print(f"card saved: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
