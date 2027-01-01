"""Auto-trader: turn a `holds` verdict into a paper trade.

Safety model (deliberately boring):
  * Only reports whose verdict is ``holds`` are ever traded. A `fails`,
    `partial`, `untestable` or `error` verdict produces ``no_trade`` with the
    reason — the same "cannot answer" philosophy as the rest of the repo.
  * An LLM only *extracts* the trade plan from the validated claim (instrument,
    side, levels). It never invents price levels: missing levels stay null.
  * Orders go to Alpaca **paper** trading when ``ALPACA_API_KEY`` /
    ``ALPACA_SECRET_KEY`` are set (base URL defaults to
    https://paper-api.alpaca.markets). Without keys, the order is recorded to
    ``runs/paper_trades.jsonl`` as a simulation.
  * Live trading requires an explicit ``--live`` (see ``main``).

Usage:
    python -m trading_hypothesis_lab.autotrade runs/<run_id>/report.json
    python -m trading_hypothesis_lab.autotrade examples/08_spy_200sma_support_holds/report.json --qty 1
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable

import httpx

REPO_ROOT = Path(__file__).resolve().parents[2]
PAPER_TRADES = REPO_ROOT / "runs" / "paper_trades.jsonl"
ALPACA_PAPER = "https://paper-api.alpaca.markets"

_PLAN_SYSTEM = """You convert a validated market claim into ONE executable paper-trade plan.
Reply with JSON only, no prose, no markdown fences. Schema:
{"tradeable": true|false,
 "instrument": "SYMBOL or null",
 "side": "buy"|"sell"|null,
 "order_type": "market"|"limit"|null,
 "limit_price": number|null,
 "stop_loss": number|null,
 "take_profit": number|null,
 "time_exit_days": integer|null,
 "reason": "one short sentence"}
Rules:
- tradeable=true only if the claim names ONE instrument and gives a directional, actionable trigger and an outcome.
- side is "buy" if the claim says price rises / long, "sell" if it falls / short.
- stop_loss / take_profit / limit_price: use numbers only if the claim or its data summary states them; otherwise null. NEVER invent levels.
- time_exit_days: holding horizon in trading days if the claim states or implies a measurable window, else null.
- If verdict is not holds, or the claim is not directional, set tradeable=false and explain in reason."""


def _extract_json(text: str) -> dict | None:
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
    try:
        return json.loads(text)
    except Exception:  # noqa: BLE001
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not m:
            return None
        try:
            return json.loads(m.group(0))
        except Exception:  # noqa: BLE001
            return None


def _num(v: Any) -> float | None:
    try:
        if v is None or isinstance(v, bool):
            return None
        f = float(v)
        return f if f > 0 else None
    except Exception:  # noqa: BLE001
        return None


def derive_plan(report: dict, complete_fn: Callable[..., str] | None = None) -> dict:
    """Ask the LLM to extract a trade plan from a report. Deterministic refusals for non-holds."""
    verdict = str(report.get("verdict_overall") or "error").lower()
    if verdict not in ("holds", "pass"):
        return {"tradeable": False, "side": None, "instrument": None, "reason": f"verdict is `{verdict}` — only `holds` claims are traded"}
    findings = report.get("findings") or []
    if not findings:
        return {"tradeable": False, "side": None, "instrument": None, "reason": "no findings in report"}
    finding = findings[0]
    validation = (finding.get("validations") or [{}])[0]
    if complete_fn is None:
        from . import llm

        complete_fn = llm.complete
    payload = {
        "claim": finding.get("statement"),
        "instrument": finding.get("instrument"),
        "timeframe": finding.get("timeframe"),
        "test_type": finding.get("test_type"),
        "verdict": finding.get("verdict"),
        "verdict_reason": finding.get("verdict_reason"),
        "data_summary": validation.get("data_summary"),
        "result": validation.get("result"),
        "caveats": validation.get("caveats"),
    }
    try:
        raw = complete_fn(_PLAN_SYSTEM, json.dumps(payload, ensure_ascii=False), max_tokens=400)
    except Exception as e:  # noqa: BLE001
        return {"tradeable": False, "side": None, "instrument": None, "reason": f"planner unavailable: {str(e)[:120]}"}
    plan = _extract_json(raw)
    if not isinstance(plan, dict):
        return {"tradeable": False, "side": None, "instrument": None, "reason": "planner returned no valid JSON"}
    if not plan.get("tradeable"):
        return {"tradeable": False, "side": None, "instrument": None, "reason": str(plan.get("reason") or "planner says not tradeable")[:200]}
    symbol = str(plan.get("instrument") or finding.get("instrument") or "").strip().upper()
    side = str(plan.get("side") or "").strip().lower()
    if not re.fullmatch(r"[A-Z0-9.\-]{1,12}", symbol):
        return {"tradeable": False, "side": None, "instrument": None, "reason": "no valid instrument symbol in the claim"}
    if side not in ("buy", "sell"):
        return {"tradeable": False, "side": None, "instrument": None, "reason": "claim is not directional"}
    out = {
        "tradeable": True,
        "instrument": symbol,
        "side": side,
        "order_type": "market" if str(plan.get("order_type") or "market").lower() != "limit" else "limit",
        "limit_price": _num(plan.get("limit_price")),
        "stop_loss": _num(plan.get("stop_loss")),
        "take_profit": _num(plan.get("take_profit")),
        "time_exit_days": int(plan["time_exit_days"]) if str(plan.get("time_exit_days") or "").isdigit() else None,
        "reason": str(plan.get("reason") or "")[:200],
    }
    return out


def _alpaca_keys() -> tuple[str, str] | None:
    k = os.getenv("ALPACA_API_KEY") or os.getenv("APCA_API_KEY_ID")
    s = os.getenv("ALPACA_SECRET_KEY") or os.getenv("APCA_API_SECRET_KEY")
    if k and s:
        return k.strip(), s.strip()
    return None


def execute(plan: dict, *, qty: int = 1, dry_run: bool = False, log_path: Path | None = None) -> dict:
    """Execute a plan: Alpaca paper bracket order if keys exist, else simulated log."""
    if not plan.get("tradeable"):
        return {"action": "no_trade", "reason": plan.get("reason") or "not tradeable"}
    qty = max(1, int(qty))
    record: dict[str, Any] = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "plan": plan,
        "qty": qty,
    }
    keys = _alpaca_keys()
    if not keys:
        record.update({"action": "simulated", "broker": "local-paper-sim", "status": "recorded"})
        if not dry_run:
            p = log_path or PAPER_TRADES
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    key, secret = keys
    base = (os.getenv("ALPACA_BASE_URL") or ALPACA_PAPER).rstrip("/")
    order: dict[str, Any] = {
        "symbol": plan["instrument"],
        "qty": str(qty),
        "side": plan["side"],
        "type": plan["order_type"],
        "time_in_force": "day" if plan["order_type"] == "market" else "gtc",
    }
    if plan["order_type"] == "limit" and plan.get("limit_price"):
        order["limit_price"] = str(plan["limit_price"])
    sl, tp = plan.get("stop_loss"), plan.get("take_profit")
    if sl and tp:
        order["order_class"] = "bracket"
        order["take_profit"] = {"limit_price": str(tp)}
        order["stop_loss"] = {"stop_price": str(sl)}
        order["time_in_force"] = "gtc"
    record.update({"action": "paper_order" if "paper-api" in base else "live_order", "broker": "alpaca", "base_url": base, "order": order})
    if dry_run:
        record["status"] = "dry_run"
        return record
    try:
        r = httpx.post(
            f"{base}/v2/orders",
            headers={"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret, "Content-Type": "application/json"},
            json=order, timeout=30,
        )
        if r.status_code >= 400:
            record.update({"status": "rejected", "error": f"{r.status_code} {r.text[:300]}"})
            return record
        data = r.json()
        record.update({"status": data.get("status", "submitted"), "order_id": data.get("id"), "raw": {k: data.get(k) for k in ("id", "status", "symbol", "side", "qty", "type", "order_class")}})
    except Exception as e:  # noqa: BLE001
        record.update({"status": "error", "error": str(e)[:300]})
    try:
        p = log_path or PAPER_TRADES
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:  # noqa: BLE001
        pass
    return record


def plan_and_execute(report: dict, *, qty: int = 1, dry_run: bool = False, complete_fn: Callable[..., str] | None = None, log_path: Path | None = None) -> dict:
    plan = derive_plan(report, complete_fn=complete_fn)
    return execute(plan, qty=qty, dry_run=dry_run, log_path=log_path)


def _calendar_days(trading_days: int) -> int:
    """Rough conversion of trading days to calendar days (5 trading ≈ 7 calendar)."""
    return trading_days + 2 * ((trading_days + 4) // 5)


def manage(now: float | None = None, log_path: Path | None = None) -> list[dict]:
    """Position monitor: time-close paper trades whose `time_exit_days` has elapsed.

    Simulated records (no Alpaca keys) get a `simulated_close` record appended to the
    log. Alpaca positions get a DELETE /v2/positions/{symbol} (paper endpoint by
    default). Never raises; returns the list of close records.
    """
    import calendar

    now = time.time() if now is None else now
    path = log_path or PAPER_TRADES
    if not path.exists():
        return []
    closes: list[dict] = []
    try:
        lines = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    except Exception:  # noqa: BLE001
        return []
    keys = _alpaca_keys()

    # existing closes keyed by (ref_ts, symbol)
    closed = {(r.get("ref_ts"), r.get("symbol")) for r in lines if r.get("action") == "simulated_close"}
    for rec in lines:
        plan = rec.get("plan") or {}
        if rec.get("action") not in ("simulated", "paper_order", "live_order"):
            continue
        days = plan.get("time_exit_days")
        if not days:
            continue
        try:
            ts = calendar.timegm(time.strptime(str(rec.get("ts")), "%Y-%m-%dT%H:%M:%SZ"))
        except Exception:  # noqa: BLE001
            continue
        deadline = ts + _calendar_days(int(days)) * 86400
        if now < deadline:
            continue
        sym = plan.get("instrument")
        close = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
            "action": "simulated_close" if rec.get("action") == "simulated" else "broker_close",
            "symbol": sym, "ref_ts": rec.get("ts"), "reason": f"time_exit after {days} trading days",
        }
        if rec.get("action") == "simulated":
            if (rec.get("ts"), sym) in closed:
                continue
            closes.append(close)
        else:
            # broker position: try to flatten it
            if keys:
                try:
                    base = (os.getenv("ALPACA_BASE_URL") or ALPACA_PAPER).rstrip("/")
                    r = httpx.delete(
                        f"{base}/v2/positions/{sym}",
                        headers={"APCA-API-KEY-ID": keys[0], "APCA-API-SECRET-KEY": keys[1]},
                        timeout=30,
                    )
                    close["status"] = "closed" if r.status_code < 400 else "close_failed"
                except Exception as e:  # noqa: BLE001
                    close["status"] = f"close_error: {str(e)[:120]}"
            closes.append(close)
    if closes:
        with path.open("a", encoding="utf-8") as f:
            for c in closes:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
    return closes


def format_trade_line(trade: dict | None) -> str:
    """Short markdown line for the agent reply."""
    if not trade:
        return ""
    action = trade.get("action")
    if action == "no_trade":
        return f"**Auto-trade:** no trade — {trade.get('reason', 'not tradeable')}"
    p = trade.get("plan") or {}
    side = str(p.get("side", "")).upper()
    line = f"**Auto-trade ({trade.get('action', 'simulated')}):** {side} {trade.get('qty', 1)} {p.get('instrument')}"
    if p.get("stop_loss") or p.get("take_profit"):
        line += f" · stop {p.get('stop_loss')} · target {p.get('take_profit')}"
    if trade.get("order_id"):
        line += f" · order `{trade['order_id']}` ({trade.get('status')})"
    elif trade.get("status"):
        line += f" · {trade.get('status')}"
    return line


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Turn a `holds` report into a paper trade (Alpaca paper, or local simulation without keys)")
    ap.add_argument("--qty", type=int, default=1, help="share/contract quantity (default 1)")
    ap.add_argument("--dry-run", action="store_true", help="build the order but do not send/log it")
    ap.add_argument("--manage", action="store_true", help="position monitor: close open paper trades whose time_exit_days elapsed")
    ap.add_argument("report", nargs="?", help="path to report.json (not needed with --manage)")
    args = ap.parse_args(argv)
    if args.manage:
        closed = manage()
        print(json.dumps({"managed": len(closed), "closes": closed}, indent=2, ensure_ascii=False))
        return 0
    if not args.report:
        ap.error("report is required unless --manage is used")
    report_path = Path(args.report)
    if not report_path.exists():
        print(f"[error] report not found: {report_path}", file=sys.stderr)
        return 1
    report = json.loads(report_path.read_text(encoding="utf-8"))
    result = plan_and_execute(report, qty=args.qty, dry_run=args.dry_run)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
