from __future__ import annotations
import sys
import json
from data_fetcher import fetch_closed_candles
from smc_engine import ENTRY_TF, H4_CANDLES, H1_CANDLES, LTF_CANDLES, analyze_setup
from ai_explainer import explain_signal
from notifier import send_alert


def format_status_update(result: dict, last_price: float) -> str:
    """Builds a concise Telegram status update for every 15m run when no trade triggers."""
    h4 = result.get("h4_bias", {})
    h1 = result.get("h1_bias", {})
    diag = result.get("diagnostics", {})
    pools = diag.get("liquidity_pools", {})

    lines = [
        f"📊 XAU/USD {result.get('entry_tf', '15min')} — Live SMC/ICT Update",
        f"💰 Price: {last_price:.2f} | 🕒 {result.get('candle_time_utc', '')[:16]} UTC",
        f"🌍 Session: {result.get('killzone', 'N/A')}",
        "",
        f"🧭 4H Bias: {h4.get('bias', 'N/A')} (H: {h4.get('last_high', '-')} | L: {h4.get('last_low', '-')})",
        f"🧭 1H Bias: {h1.get('bias', 'N/A')} (H: {h1.get('last_high', '-')} | L: {h1.get('last_low', '-')})",
    ]

    if diag:
        lines.extend([
            "",
            f"📌 Zone: {diag.get('h1_pd_zone', 'N/A')} ({'Valid ✅' if diag.get('valid_pd_zone') else 'Wait ⏳'})",
            f"🔄 Break: {diag.get('ltf_structure_break') or 'None'} | CISD: {'✅' if diag.get('cisd_confirmed') else '❌'}",
            f"💧 Sweep: {'✅' if diag.get('sweep_found') else '❌'} | FVG: {'✅' if diag.get('fvg_found') else '❌'} | iFVG: {'✅' if diag.get('ifvg_found') else '❌'} | OB: {'✅' if diag.get('ob_found') else '❌'}",
            "",
            f"🎯 Asian H/L: {pools.get('asian_high', '-')} / {pools.get('asian_low', '-')}",
            f"🎯 PDH / PDL: {pools.get('pdh', '-')} / {pools.get('pdl', '-')}",
        ])
        if pools.get("eqh") or pools.get("eql"):
            lines.append(f"🎯 EQH: {pools.get('eqh') or '-'} | EQL: {pools.get('eql') or '-'}")

    lines.extend([
        "",
        f"⏳ Status: {result.get('note', 'Waiting for full confluence.')}",
    ])
    return "\n".join(lines)


def run_test_mode() -> None:
    sample_setup = {
        "setup_valid": True,
        "strategy_name": "ICT Sweep + MSS/BOS + FVG",
        "symbol": "XAU/USD",
        "entry_tf": "15min",
        "candle_time_utc": "2026-12-22 12:30:00+00:00",
        "killzone": "NewYork",
        "direction": "SELL",
        "entry": 3602.50,
        "stop_loss": 3609.20,
        "tp1": 3589.10,
        "tp2": 3560.00,
        "risk_points": 6.70,
        "rr_tp1": 2.0,
        "position_sizing": {"account_balance": 1000.0, "max_risk_pct": 0.45, "recommended_lot_size": 0.01, "est_dollar_risk": 6.70},
        "h4_bias": {"bias": "BEARISH", "last_high": 3687.86, "last_low": 3628.54, "reason": "Latest BOS (SELL)"},
        "h1_bias": {"bias": "BEARISH", "last_high": 3630.03, "last_low": 3612.19, "reason": "Latest BOS (SELL)"},
        "liquidity_sweep": {"pool": "Asian High (BSL)", "level": 3607.80, "swept_extreme": 3608.50},
        "ltf_structure_event": {"type": "MSS", "direction": "SELL", "broken_level": 3604.10, "displacement": True},
        "cisd": {"confirmed": True, "level": 3605.20},
        "fvg": {"type": "Bearish FVG", "low": 3600.00, "high": 3605.00, "ce": 3602.50},
        "order_block": {"type": "Bearish OB", "low": 3605.10, "high": 3608.50, "mean_threshold": 3606.80},
    }
    print("Test Mode: Sample full SMC/ICT JSON -> Gemini Tamil Brief...")
    brief = explain_signal(sample_setup)
    send_alert(brief)


def run_live_scan(ignore_killzone: bool = False) -> None:
    print(f"Fetching XAU/USD candles (4h={H4_CANDLES}, 1h={H1_CANDLES}, {ENTRY_TF}={LTF_CANDLES})...")
    h4 = fetch_closed_candles("XAU/USD", "4h", outputsize=H4_CANDLES)
    h1 = fetch_closed_candles("XAU/USD", "1h", outputsize=H1_CANDLES)
    ltf = fetch_closed_candles("XAU/USD", ENTRY_TF, outputsize=LTF_CANDLES)
    last_price = float(ltf["close"].iloc[-1])

    result = analyze_setup(h4, h1, ltf, ignore_killzone=ignore_killzone)
    if not result.get("setup_valid"):
        print("No valid setup on this candle close — sending status update to Telegram:")
        print(json.dumps(result, indent=2))
        send_alert(format_status_update(result, last_price))
        return

    brief = explain_signal(result)
    send_alert(brief)


if __name__ == "__main__":
    if "--test" in sys.argv:
        run_test_mode()
    else:
        run_live_scan(ignore_killzone=("--anytime" in sys.argv))
