"""Tests for the auto-trader planner/executor (no network, no LLM backend required)."""
from __future__ import annotations

import json
from pathlib import Path

from trading_hypothesis_lab import autotrade

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _report(name: str) -> dict:
    return json.loads((EXAMPLES / name / "report.json").read_text(encoding="utf-8"))


def test_non_holds_verdict_never_trades():
    plan = autotrade.derive_plan(_report("06_orb_pine_strategy_backtest"), complete_fn=lambda *a, **k: "{}")
    assert plan["tradeable"] is False
    assert "fails" in plan["reason"]
    trade = autotrade.execute(plan)
    assert trade["action"] == "no_trade"


def test_untestable_verdict_never_trades():
    plan = autotrade.derive_plan(_report("03_rsi_divergence_xauusd"), complete_fn=lambda *a, **k: "{}")
    assert plan["tradeable"] is False
    assert "untestable" in plan["reason"]


def test_planner_json_is_validated_and_clamped(monkeypatch, tmp_path):
    monkeypatch.delenv("ALPACA_API_KEY", raising=False)
    monkeypatch.delenv("ALPACA_SECRET_KEY", raising=False)
    monkeypatch.delenv("APCA_API_KEY_ID", raising=False)
    monkeypatch.delenv("APCA_API_SECRET_KEY", raising=False)
    fake = lambda *a, **k: json.dumps({
        "tradeable": True, "instrument": "spy", "side": "buy", "order_type": "market",
        "limit_price": None, "stop_loss": 400, "take_profit": 600, "time_exit_days": 10,
        "reason": "price closes higher 10 days later",
    })
    log = tmp_path / "trades.jsonl"
    trade = autotrade.plan_and_execute(_report("08_spy_200sma_support_holds"), qty=2, complete_fn=fake, log_path=log)
    assert trade["action"] == "simulated"
    assert trade["plan"]["instrument"] == "SPY" and trade["plan"]["side"] == "buy"
    assert trade["plan"]["stop_loss"] == 400 and trade["plan"]["take_profit"] == 600
    assert trade["qty"] == 2
    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["action"] == "simulated"


def test_planner_garbage_or_non_directional_no_trade():
    bad = lambda *a, **k: "not json at all"
    assert autotrade.derive_plan(_report("08_spy_200sma_support_holds"), complete_fn=bad)["tradeable"] is False
    directional_missing = lambda *a, **k: json.dumps({"tradeable": True, "instrument": "SPY", "side": "hold", "reason": "x"})
    plan = autotrade.derive_plan(_report("08_spy_200sma_support_holds"), complete_fn=directional_missing)
    assert plan["tradeable"] is False and "directional" in plan["reason"]


def test_format_trade_line():
    line = autotrade.format_trade_line({"action": "simulated", "qty": 1, "status": "recorded", "plan": {"side": "buy", "instrument": "SPY", "stop_loss": 400, "take_profit": 600}})
    assert "BUY 1 SPY" in line and "stop 400" in line
    assert "no trade" in autotrade.format_trade_line({"action": "no_trade", "reason": "verdict is `untestable`"})
