"""Agentic loop: watch GitHub issue comments for YouTube trading videos, run the
pipeline on each one, and reply with the verdict and a verdict card.

Usage:
    set GITHUB_TOKEN=...            (or have git-credential-manager stored credentials)
    python -m trading_hypothesis_lab.agent --repo rsipavan/TradingHypothesisLab --issue 5 --once
    python -m trading_hypothesis_lab.agent --issue 5 --watch --interval 300

How it works:
  1. List comments on the watched issue(s) via the GitHub REST API.
  2. Skip comments written by the agent (marked ``<!-- thl-agent -->``).
  3. For every new comment containing a YouTube URL, run
     ``python -m trading_hypothesis_lab.orchestrate <url>``.
  4. Render ``verdicts/<run_id>.png`` with ``card.py`` and upload it to the repo
     (Contents API), then post a reply comment with the verdict, the reason,
     the numbers, and the card image.
  5. Remember processed comments in a local state file so a re-run never
     double-replies.

``--dry-run`` runs the pipeline and prints the planned replies without writing
anything to GitHub.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import httpx

MARKER = "<!-- thl-agent -->"
REPLY_TO_RE = re.compile(r"<!-- thl-agent:reply-to:(\d+) -->")
YT_RE = re.compile(
    r"https?://(?:www\.|m\.)?(?:youtube\.com/(?:watch\?[^\s<>()\"']+|shorts/[A-Za-z0-9_-]{6,})|youtu\.be/[A-Za-z0-9_-]{6,})"
)
REPO_ROOT = Path(__file__).resolve().parents[2]
STATE_DEFAULT = REPO_ROOT / "runs" / "agent_state.json"


# --------------------------------------------------------------------------- helpers

def find_youtube_urls(text: str) -> list[str]:
    """Return unique YouTube URLs found in ``text`` (trailing punctuation stripped)."""
    out: list[str] = []
    for m in YT_RE.finditer(text or ""):
        url = m.group(0).rstrip(".,;:!?)\\]}>'\"")
        if url not in out:
            out.append(url)
    return out


def load_state(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            pass
    return {"processed": [], "urls": []}


def save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def get_token() -> str | None:
    tok = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if tok:
        return tok.strip()
    # fall back to the credential helper (git-credential-manager) on this machine
    try:
        out = subprocess.run(
            ["git", "credential", "fill"],
            input="protocol=https\nhost=github.com\n\n",
            capture_output=True, text=True, timeout=15,
        ).stdout
        for line in out.splitlines():
            if line.startswith("password="):
                return line.split("=", 1)[1].strip()
    except Exception:  # noqa: BLE001
        pass
    return None


# --------------------------------------------------------------------------- github

class GitHub:
    def __init__(self, token: str, repo: str, dry_run: bool = False, timeout: float = 30.0):
        self.repo = repo
        self.dry_run = dry_run
        self._client = httpx.Client(
            base_url="https://api.github.com",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "trading-hypothesis-lab-agent",
            },
            timeout=timeout,
        )

    def issue_comments(self, issue: int) -> list[dict]:
        out: list[dict] = []
        page = 1
        while True:
            r = self._client.get(f"/repos/{self.repo}/issues/{issue}/comments", params={"per_page": 100, "page": page})
            r.raise_for_status()
            batch = r.json()
            out.extend(batch)
            if len(batch) < 100:
                break
            page += 1
        return out

    def create_comment(self, issue: int, body: str) -> dict | None:
        if self.dry_run:
            return {"html_url": "(dry-run)"}
        r = self._client.post(f"/repos/{self.repo}/issues/{issue}/comments", json={"body": body})
        r.raise_for_status()
        return r.json()

    def upload_file(self, path: str, data: bytes, message: str, branch: str = "master") -> str:
        """Create or update a file in the repo via the Contents API; returns the raw URL."""
        if self.dry_run:
            return f"https://raw.githubusercontent.com/{self.repo}/{branch}/{path}"
        sha = None
        r = self._client.get(f"/repos/{self.repo}/contents/{path}", params={"ref": branch})
        if r.status_code == 200:
            sha = r.json().get("sha")
        payload: dict[str, Any] = {
            "message": message,
            "content": base64.b64encode(data).decode("ascii"),
            "branch": branch,
        }
        if sha:
            payload["sha"] = sha
        r = self._client.put(f"/repos/{self.repo}/contents/{path}", json=payload)
        r.raise_for_status()
        return f"https://raw.githubusercontent.com/{self.repo}/{branch}/{path}"


# --------------------------------------------------------------------------- pipeline

def run_pipeline(url: str, repo_root: Path, timeout: int = 1800, timeframe: str | None = "1") -> tuple[int, str, str, Path | None]:
    """Run the orchestrate pipeline for one URL. Returns (returncode, stdout, stderr, run_dir)."""
    runs_dir = repo_root / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    before = {p.name for p in runs_dir.iterdir() if p.is_dir()}
    env = dict(os.environ)
    env.setdefault("PYTHONIOENCODING", "utf-8:replace")
    cmd = [sys.executable, "-m", "trading_hypothesis_lab.orchestrate", url]
    if timeframe:
        cmd += ["--timeframe", timeframe]
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(repo_root), capture_output=True, text=True, timeout=timeout, env=env,
            encoding="utf-8", errors="replace",
        )
    except subprocess.TimeoutExpired:
        return 124, "", f"pipeline timed out after {timeout}s", None
    new_dirs = [p for p in runs_dir.iterdir() if p.is_dir() and p.name not in before and (p / "report.json").exists()]
    if not new_dirs:
        return proc.returncode, proc.stdout, proc.stderr, None
    new_dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return proc.returncode, proc.stdout, proc.stderr, new_dirs[0]


def _shorten(text: str, n: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def build_reply(report: dict, author: str, card_url: str | None, repo: str, trade: dict | None = None, reply_to: int | str | None = None) -> str:
    """Build the issue comment body from a report (and optional auto-trade record)."""
    verdict = str(report.get("verdict_overall") or "error").lower()
    findings = report.get("findings") or []
    main = findings[0] if findings else {}
    reason = main.get("verdict_reason") or report.get("overall_reason") or "no reason recorded"
    claim = main.get("statement") or (report.get("video_summary") or {}).get("topic") or ""
    v = (main.get("validations") or [{}])[0]
    data_line = ""
    if v.get("data_summary"):
        data_line = str(v["data_summary"])
    elif v.get("result"):
        data_line = str(v["result"])

    icon = {"holds": "✅", "fails": "❌", "partial": "🟡", "untestable": "🟡", "error": "⚪"}.get(verdict, "⚪")
    header = f"{MARKER}<!-- thl-agent:reply-to:{reply_to} -->" if reply_to is not None else MARKER
    lines = [header, f"**Verdict: {icon} `{verdict.upper()}`** — {_shorten(reason, 240)}", ""]
    if claim:
        lines += [f"> {_shorten(claim, 320)}", ""]
    if data_line:
        lines += [f"**Data:** {_shorten(data_line, 300)}", ""]
    if trade is not None:
        from .autotrade import format_trade_line

        tline = format_trade_line(trade)
        if tline:
            lines += [tline, ""]
    if card_url:
        lines += [f"![verdict card]({card_url})", ""]
    lines += [
        f"_Ran automatically on @{author}'s video link — verdict computed in code from measured data, not LLM-judged._ "
        f"Code & method: https://github.com/{repo}#readme",
    ]
    return "\n".join(lines)


def build_failure_reply(url: str, author: str, err: str, repo: str, reply_to: int | str | None = None) -> str:
    header = f"{MARKER}<!-- thl-agent:reply-to:{reply_to} -->" if reply_to is not None else MARKER
    return (
        f"{header}\n**Could not process** {url} — {_shorten(err, 200)}\n\n"
        f"_Ran automatically on @{author}'s video link. Most common cause: the video has no transcripts enabled, "
        f"or the pipeline backend is not configured. Try a different public video with captions._\n"
        f"Code & method: https://github.com/{repo}#readme"
    )


# --------------------------------------------------------------------------- agent loop

def process_once(gh: GitHub, args: argparse.Namespace, state: dict) -> int:
    """Handle all new video-request comments on the watched issue(s). Returns number handled."""
    handled = 0
    state_path = Path(args.state)
    processed = set(state.get("processed", []))
    for issue in args.issue:
        try:
            comments = gh.issue_comments(issue)
        except Exception as e:  # noqa: BLE001
            print(f"[agent] cannot list comments for issue #{issue}: {e}", file=sys.stderr)
            continue
        replied_to: set[str] = set()
        for c in comments:
            for m in REPLY_TO_RE.finditer(c.get("body") or ""):
                replied_to.add(m.group(1))
        for c in comments:
            body = c.get("body") or ""
            if MARKER in body:
                continue
            cid = str(c.get("id"))
            key = f"{issue}:{cid}"
            urls = find_youtube_urls(body)
            if not urls or key in processed or cid in replied_to:
                continue
            author = (c.get("user") or {}).get("login") or "someone"
            for url in urls:
                print(f"[agent] new video from @{author} on #{issue}: {url}", flush=True)
                rc, out, err, run_dir = run_pipeline(url, REPO_ROOT, timeout=args.timeout, timeframe=getattr(args, "timeframe", "1"))
                if run_dir is None:
                    fail_msg = (err or out or f"pipeline exited {rc}").strip().splitlines()
                    fail_msg = fail_msg[-1] if fail_msg else f"pipeline exited {rc}"
                    reply = build_failure_reply(url, author, fail_msg, gh.repo, reply_to=cid)
                    print(f"[agent] pipeline failed: {fail_msg}", flush=True)
                else:
                    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
                    card_url = None
                    try:
                        from .card import render_card

                        img = render_card(report)
                        buf = __import__("io").BytesIO()
                        img.save(buf, format="PNG", optimize=True)
                        card_path = f"verdicts/{report.get('run_id', run_dir.name)}.png"
                        card_url = gh.upload_file(card_path, buf.getvalue(), f"verdict card: {report.get('run_id', run_dir.name)}")
                    except Exception as e:  # noqa: BLE001
                        print(f"[agent] card/upload failed (continuing without image): {e}", file=sys.stderr)
                    trade = None
                    if getattr(args, "autotrade", False):
                        try:
                            from .autotrade import plan_and_execute

                            trade = plan_and_execute(report, qty=getattr(args, "trade_qty", 1))
                            print(f"[agent] autotrade: {trade.get('action')} {trade.get('reason', '')[:80]}", flush=True)
                        except Exception as e:  # noqa: BLE001
                            print(f"[agent] autotrade failed: {e}", file=sys.stderr)
                    reply = build_reply(report, author, card_url, gh.repo, trade=trade, reply_to=cid)
                    print(f"[agent] verdict: {report.get('verdict_overall')} (run {run_dir.name})", flush=True)
                if args.dry_run:
                    print("---- planned reply ----\n" + reply + "\n-----------------------", flush=True)
                else:
                    try:
                        res = gh.create_comment(issue, reply)
                        print(f"[agent] replied: {res.get('html_url')}", flush=True)
                    except Exception as e:  # noqa: BLE001
                        print(f"[agent] could not post reply: {e}", file=sys.stderr)
                        continue
                handled += 1
            processed.add(key)
            state["processed"] = sorted(processed)
            save_state(state_path, state)
    return handled


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="TradingHypothesisLab agent — watch issue comments for YouTube videos and reply with verdicts")
    ap.add_argument("--repo", default="rsipavan/TradingHypothesisLab", help="owner/name (default: rsipavan/TradingHypothesisLab)")
    ap.add_argument("--issue", type=int, action="append", help="issue number to watch (repeatable; default: 5)")
    ap.add_argument("--state", default=str(STATE_DEFAULT), help="path to state file (default: runs/agent_state.json)")
    ap.add_argument("--once", action="store_true", help="run one pass and exit (default)")
    ap.add_argument("--watch", action="store_true", help="keep polling")
    ap.add_argument("--interval", type=int, default=300, help="seconds between polls with --watch (default 300)")
    ap.add_argument("--timeout", type=int, default=1800, help="pipeline timeout in seconds per video")
    ap.add_argument("--timeframe", default="1", help="force this analysis timeframe for every claim (default 1 = 1-minute; use 'auto' to respect the claim/config)")
    ap.add_argument("--autotrade", action="store_true", help="if a video's claim verdict is `holds`, place a paper trade (Alpaca paper if keys set, else simulated)")
    ap.add_argument("--trade-qty", type=int, default=1, help="quantity per auto-trade (default 1)")
    ap.add_argument("--dry-run", action="store_true", help="run the pipeline and print replies; do not touch GitHub")
    args = ap.parse_args(argv)
    args.issue = args.issue or [5]
    if str(args.timeframe).strip().lower() in ("auto", "", "claim"):
        args.timeframe = None

    # Without an LLM backend the pipeline can only return "couldn't analyze" — don't
    # post that as a verdict. (e.g. a CI run before the repo secret is configured.)
    try:
        from . import llm as _llm

        if _llm.available_backend() is None:
            print("[agent] no LLM backend configured (DEEPSEEK_API_KEY / GEMINI_API_KEY / ANTHROPIC_API_KEY) — skipping this pass without replying", flush=True)
            return 0
    except Exception:  # noqa: BLE001
        pass

    token = get_token()
    if not token and not args.dry_run:
        print("[agent] no GITHUB_TOKEN / GH_TOKEN and no stored credential found", file=sys.stderr)
        return 1
    gh = GitHub(token or "", args.repo, dry_run=args.dry_run)
    state = load_state(Path(args.state))

    print(f"[agent] watching {args.repo} issue(s) {args.issue} | dry_run={args.dry_run} | state={args.state}", flush=True)
    while True:
        if getattr(args, "autotrade", False):
            try:
                from .autotrade import manage

                closed = manage()
                if closed:
                    print(f"[agent] position monitor closed {len(closed)} paper trade(s): {[c.get('symbol') for c in closed]}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[agent] position monitor error: {e}", file=sys.stderr)
        n = process_once(gh, args, state)
        print(f"[agent] pass complete — handled {n} new video(s)", flush=True)
        if args.once or not args.watch:
            break
        time.sleep(max(30, args.interval))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
