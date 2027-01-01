"""Backend-agnostic LLM completion.

One function — `complete(system, prompt) -> str`. Auto-detects what's available,
in this order:

  1. `claude` CLI on PATH (Claude Code) — runs `claude -p` in print mode using your
     existing subscription. No API key needed. This is the default.
  2. ANTHROPIC_API_KEY set — Anthropic Python SDK (`pip install trading-hypothesis-lab[anthropic]`).
  3. GEMINI_API_KEY set — google-generativeai, gemini-2.0-flash, whose free tier
     comfortably covers this workload (`pip install trading-hypothesis-lab[gemini]`).
  4. Nothing available — raise LlmUnavailable with a clear message.

Force a backend with the env var AGENT_RESEARCH_LAB_LLM in {claude_cli, anthropic, gemini}.

The point of this module: the repo runs on whatever AI you already have. No required
paid key. Adding another backend is one function here; the rest of the pipeline never
sees the difference.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

# Load .env from the repo root so every entry point (llm, card, autotrade) sees the
# same backend settings even when it does not import config.py first.
try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
except Exception:  # pragma: no cover
    pass

_DEFAULT_TIMEOUT = 180  # seconds — extraction over a long transcript can take a bit


class LlmUnavailable(RuntimeError):
    """No usable LLM backend was found / configured."""


class LlmError(RuntimeError):
    """A backend was found but the call failed."""


def available_backend() -> str | None:
    """Return the backend that would be used, or None if none is available.
    Honors the AGENT_RESEARCH_LAB_LLM override."""
    forced = os.getenv("AGENT_RESEARCH_LAB_LLM", "").strip().lower()
    if forced == "claude_cli":
        return "claude_cli" if _claude_cli_path() else None
    if forced == "anthropic":
        return "anthropic" if os.getenv("ANTHROPIC_API_KEY") else None
    if forced == "deepseek":
        return "deepseek" if os.getenv("DEEPSEEK_API_KEY") else None
    if forced == "gemini":
        return "gemini" if os.getenv("GEMINI_API_KEY") else None
    # auto-detect
    if _claude_cli_path():
        return "claude_cli"
    if os.getenv("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.getenv("DEEPSEEK_API_KEY"):
        return "deepseek"
    if os.getenv("GEMINI_API_KEY"):
        return "gemini"
    return None


def complete(system: str, prompt: str, *, model: str | None = None, max_tokens: int = 2000,
             timeout: int = _DEFAULT_TIMEOUT) -> str:
    """Run a single completion. Returns the model's text output (stripped).

    Raises LlmUnavailable if no backend is configured, LlmError if the call fails.
    """
    backend = available_backend()
    if backend is None:
        raise LlmUnavailable(
            "no LLM backend available. Either:\n"
            "  - install the Claude Code CLI (`claude` on PATH) — no API key needed, or\n"
            "  - set ANTHROPIC_API_KEY (pip install 'trading-hypothesis-lab[anthropic]'), or\n"
            "  - set GEMINI_API_KEY (pip install 'trading-hypothesis-lab[gemini]')"
        )
    if backend == "claude_cli":
        return _complete_claude_cli(system, prompt, model=model, timeout=timeout)
    if backend == "anthropic":
        return _complete_anthropic(system, prompt, model=model, max_tokens=max_tokens)
    if backend == "deepseek":
        return _complete_deepseek(system, prompt, model=model, max_tokens=max_tokens, timeout=timeout)
    if backend == "gemini":
        return _complete_gemini(system, prompt, max_tokens=max_tokens)
    raise LlmUnavailable(f"unknown backend '{backend}'")  # pragma: no cover


# ---------------------------------------------------------------------------
# backend: claude CLI (default — uses the user's Claude Code subscription, $0)
# ---------------------------------------------------------------------------


def _claude_cli_path() -> str | None:
    return shutil.which("claude")


def _complete_claude_cli(system: str, prompt: str, *, model: str | None, timeout: int) -> str:
    claude = _claude_cli_path()
    if not claude:  # pragma: no cover - guarded by available_backend
        raise LlmUnavailable("claude CLI not on PATH")
    # `claude -p` (print mode) reads the prompt from stdin when no positional prompt
    # is given — feed it there to avoid OS arg-length limits on long transcripts.
    full = f"{system}\n\n---\n\n{prompt}" if system else prompt
    cmd = [claude, "-p"]
    if model:
        cmd += ["--model", model]
    # Run the CLI with its own auth (Claude Code subscription). If ANTHROPIC_API_KEY /
    # ANTHROPIC_AUTH_TOKEN are set in our environment, the CLI would try to use them —
    # which fails if they aren't valid raw API keys. We chose the CLI backend on
    # purpose; strip those so it falls back to subscription auth. (If you want the CLI
    # to use an API key, use AGENT_RESEARCH_LAB_LLM=anthropic instead.)
    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
    try:
        result = subprocess.run(
            cmd,
            input=full,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout,
            check=False,
            env=env,
        )
    except FileNotFoundError as e:  # pragma: no cover
        raise LlmUnavailable(f"claude CLI not runnable: {e}") from e
    except subprocess.TimeoutExpired as e:
        raise LlmError(f"claude CLI timed out after {timeout}s") from e
    out = (result.stdout or "").strip()
    # The CLI sometimes exits 0 but prints an auth/config error to stdout instead of a
    # real answer — catch the obvious ones.
    if out.lower().startswith(("invalid api key", "error:", "authentication")) or "fix external api key" in out.lower():
        raise LlmError(f"claude CLI error: {out[:200]}")
    if result.returncode != 0:
        raise LlmError(f"claude CLI exited {result.returncode}: {(result.stderr or out).strip()[:400]}")
    if not out:
        raise LlmError("claude CLI returned empty output")
    return out


# ---------------------------------------------------------------------------
# backend: Anthropic API
# ---------------------------------------------------------------------------


def _complete_anthropic(system: str, prompt: str, *, model: str | None, max_tokens: int) -> str:
    try:
        import anthropic
    except ImportError as e:  # pragma: no cover
        raise LlmUnavailable("anthropic SDK not installed — pip install 'trading-hypothesis-lab[anthropic]'") from e
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key:  # pragma: no cover - guarded
        raise LlmUnavailable("ANTHROPIC_API_KEY not set")
    client = anthropic.Anthropic(api_key=key)
    try:
        resp = client.messages.create(
            model=model or os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6"),
            max_tokens=max_tokens,
            system=system or anthropic.NOT_GIVEN,
            messages=[{"role": "user", "content": prompt}],
        )
    except Exception as e:  # noqa: BLE001
        raise LlmError(f"Anthropic API call failed: {e}") from e
    text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()
    if not text:
        raise LlmError("Anthropic API returned no text")
    return text


# ---------------------------------------------------------------------------
# backend: DeepSeek (OpenAI-compatible chat completions; official API or any
# OpenAI-compatible gateway such as Experiential Labs via DEEPSEEK_BASE_URL)
# ---------------------------------------------------------------------------


def _deepseek_models(model: str | None) -> list[str]:
    # The pipeline passes Anthropic-style per-step model names (e.g.
    # "claude-haiku-4-5-..."). Only treat a model name as a DeepSeek model if it
    # actually names one; otherwise fall back to DEEPSEEK_MODEL / defaults.
    for candidate in (model, os.getenv("DEEPSEEK_MODEL")):
        if candidate and "deepseek" in candidate.lower():
            return [candidate]
    base = (os.getenv("DEEPSEEK_BASE_URL") or "https://api.deepseek.com/v1").lower()
    if "experiential" in base:
        return ["deepseek-v4.1-flash-1214-uncensored", "deepseek-v4.1-flash-uncensored"]
    if "openrouter" in base:
        return ["deepseek/deepseek-chat", "deepseek/deepseek-r1"]
    return ["deepseek-chat", "deepseek-reasoner"]


def _complete_deepseek(system: str, prompt: str, *, model: str | None, max_tokens: int, timeout: int) -> str:
    key = os.getenv("DEEPSEEK_API_KEY")
    if not key:  # pragma: no cover - guarded
        raise LlmUnavailable("DEEPSEEK_API_KEY not set")
    base = (os.getenv("DEEPSEEK_BASE_URL") or "https://api.deepseek.com/v1").rstrip("/")
    try:
        import httpx
    except ImportError as e:  # pragma: no cover
        raise LlmUnavailable("httpx not installed (it is a core dependency)") from e
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    last_err = ""
    # Reasoning modes can burn the whole token budget on reasoning_content, leaving
    # empty content on long prompts (code synthesis). Default to thinking off; set
    # DEEPSEEK_THINKING=on to keep it.
    thinking = os.getenv("DEEPSEEK_THINKING", "off").strip().lower() in ("on", "1", "true", "yes")
    extra: dict[str, Any] = {} if thinking else {"enable_thinking": False}
    for model_name in _deepseek_models(model):
        try:
            payload = {"model": model_name, "messages": messages, "max_tokens": max_tokens, **extra}
            r = httpx.post(
                f"{base}/chat/completions",
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json=payload,
                timeout=timeout,
            )
            if r.status_code == 400 and extra and "thinking" in r.text.lower():
                # gateway doesn't know enable_thinking — retry plain
                extra = {}
                r = httpx.post(
                    f"{base}/chat/completions",
                    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                    json={"model": model_name, "messages": messages, "max_tokens": max_tokens},
                    timeout=timeout,
                )
        except Exception as e:  # noqa: BLE001
            raise LlmError(f"DeepSeek API call failed: {e}") from e
        if r.status_code in (400, 404):
            # retired / unknown model name — try the next candidate
            last_err = f"{r.status_code} {r.text[:200]}"
            continue
        if r.status_code >= 400:
            raise LlmError(f"DeepSeek API call failed: {r.status_code} {r.text[:300]}")
        try:
            data = r.json()
            choice = data["choices"][0]
            text = (choice["message"].get("content") or "").strip()
        except Exception as e:  # noqa: BLE001
            raise LlmError(f"DeepSeek API returned an unexpected shape: {str(e)[:200]}") from e
        if not text:
            # Reasoning models can spend the whole max_tokens budget on reasoning_content
            # and return empty content (finish_reason=length). Retry once with a bigger
            # budget before giving up.
            finish = choice.get("finish_reason")
            if max_tokens and max_tokens < 16000:
                bigger = min(16000, max(max_tokens * 2, 8000))
                try:
                    r2 = httpx.post(
                        f"{base}/chat/completions",
                        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                        json={"model": model_name, "messages": messages, "max_tokens": bigger},
                        timeout=timeout,
                    )
                    if r2.status_code < 400:
                        d2 = r2.json()
                        c2 = d2["choices"][0]["message"].get("content") or ""
                        if c2.strip():
                            return c2.strip()
                except Exception:  # noqa: BLE001
                    pass
            raise LlmError(f"DeepSeek API returned no text (finish_reason={finish})")
        return text
    raise LlmError(f"DeepSeek API call failed: {last_err}")


# ---------------------------------------------------------------------------
# backend: Gemini API (free tier covers this workload)
# ---------------------------------------------------------------------------


def _complete_gemini(system: str, prompt: str, *, max_tokens: int) -> str:
    try:
        import google.generativeai as genai
    except ImportError as e:  # pragma: no cover
        raise LlmUnavailable("google-generativeai not installed — pip install 'trading-hypothesis-lab[gemini]'") from e
    key = os.getenv("GEMINI_API_KEY")
    if not key:  # pragma: no cover - guarded
        raise LlmUnavailable("GEMINI_API_KEY not set")
    genai.configure(api_key=key)
    # Gemini model names get retired over time. Try the configured one first, then
    # current-generation fallbacks, instead of failing on a stale hard-coded name.
    forced = os.getenv("GEMINI_MODEL")
    candidates = [forced] if forced else ["gemini-3.8-flash", "gemini-2.5-flash", "gemini-2.0-flash"]
    last_err: Exception | None = None
    for model_name in candidates:
        try:
            model = genai.GenerativeModel(model_name, system_instruction=system or None)
            resp = model.generate_content(prompt, generation_config={"max_output_tokens": max_tokens})
        except Exception as e:  # noqa: BLE001
            last_err = e
            msg = str(e).lower()
            if "404" in msg or "not found" in msg or "no longer available" in msg:
                continue  # retired model — try the next candidate
            raise LlmError(f"Gemini API call failed: {e}") from e
        text = (getattr(resp, "text", "") or "").strip()
        if not text:
            raise LlmError("Gemini API returned no text")
        return text
    raise LlmError(f"Gemini API call failed: {last_err}")
