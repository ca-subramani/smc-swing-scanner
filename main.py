from __future__ import annotations
import html
import sys
import json
from data_fetcher import fetch_closed_candles
from smc_engine import ENTRY_TF, H4_CANDLES, H1_CANDLES, LTF_CANDLES, analyze_setup
from ai_explainer import explain_signal
from notifier import send_alert, send_document
from chart_renderer import render_market_chart

DIVIDER = "──────────────────"


def _fmt_levels(levels: list | None) -> str:
    """Formats up to 2 recent liquidity levels cleanly without list brackets."""
    if not levels:
        return "-"
    return ", ".join(f"{float(x):.2f}" for x in levels[-2:])


def _bias_icon(bias: str | None) -> str:
    if bias == "BULLISH":
        return "🟢"
    if bias == "BEARISH":
        return "🔴"
    return "⚪"


def format_status_update(result: dict, last_price: float) -> str:
    """Clean, line-by-line, non-italic Telegram HTML card with emoji status icons."""
    h4 = result.get("h4_bias") or {}
    h1 = result.get("h1_bias") or {}
    diag = result.get("diagnostics") or {}
    pools = diag.get("liquidity_pools") or {}

    tf = result.get("entry_tf", "15min").replace("min", "M").upper()
    ts = result.get("candle_time_utc", "")[11:16] or "--:--"
    raw_session = result.get("killzone", "N/A")
    session = "New York" if raw_session == "NewYork" else raw_session

    lines = [
        f"<b>🟡  XAU/USD  ·  {tf} SCAN</b>",
        "",
        DIVIDER,
        "",
        f"Price = <code>{last_price:.2f}</code>",
        f"Session = <code>{html.escape(session)}</code>",
        f"Time = <code>{ts} UTC</code>",
        "",
        DIVIDER,
    ]

    if not h4 and not h1:
        lines.extend([
            "",
            "<b>KILLZONE SCHEDULE (IST)</b>",
            "",
            "London = <code>12:30 - 3:30 PM</code>",
            "New York = <code>5:30 - 8:30 PM</code>",
            "",
            DIVIDER,
            "",
            "<b>STATUS</b>",
            "",
            "⏸  Scanner on standby until next Killzone.",
        ])
        return "\n".join(lines)

    h4_bias = h4.get("bias", "NEUTRAL")
    h1_bias = h1.get("bias", "NEUTRAL")
    zone = diag.get("h1_pd_zone", "N/A")
    zone_tag = "Valid ✅" if diag.get("valid_pd_zone") else "Wait"

    lines.extend([
        "",
        "<b>MARKET STRUCTURE</b>",
        "",
        f"{_bias_icon(h4_bias)}  4H Bias = <code>{h4_bias}</code>",
        f"4H Range = <code>{h4.get('last_low', '-')} – {h4.get('last_high', '-')}</code>",
        "",
        f"{_bias_icon(h1_bias)}  1H Bias = <code>{h1_bias}</code>",
        f"1H Range = <code>{h1.get('last_low', '-')} – {h1.get('last_high', '-')}</code>",
        "",
        f"1H Zone = <code>{zone}</code> ({zone_tag})",
    ])

    if diag:
        brk = diag.get("ltf_structure_break") or "None"
        cisd = "✅" if diag.get("cisd_confirmed") else "❌"
        sweep = "✅" if diag.get("sweep_found") else "❌"
        ob = "✅" if diag.get("ob_found") else "❌"
        fvg = "✅" if diag.get("fvg_found") else "❌"
        ifvg = "✅" if diag.get("ifvg_found") else "❌"

        lines.extend([
            "",
            DIVIDER,
            "",
            "<b>SMC / ICT CHECKLIST</b>",
            "",
            f"Break = {brk}",
            f"CISD = {cisd}",
            f"Sweep = {sweep}",
            f"OB = {ob}",
            f"FVG = {fvg}",
            f"iFVG = {ifvg}",
            "",
            DIVIDER,
            "",
            "<b>LIQUIDITY POOLS</b>",
            "",
            f"Asian H = <code>{pools.get('asian_high', '-')}</code>",
            f"Asian L = <code>{pools.get('asian_low', '-')}</code>",
            f"PDH = <code>{pools.get('pdh', '-')}</code>",
            f"PDL = <code>{pools.get('pdl', '-')}</code>",
            f"EQH = <code>{_fmt_levels(pools.get('eqh'))}</code>",
            f"EQL = <code>{_fmt_levels(pools.get('eql'))}</code>",
        ])

    note = html.escape(result.get("note", "Waiting for full textbook confluence."))
    lines.extend([
        "",
        DIVIDER,
        "",
        "<b>STATUS</b>",
        "",
        f"⏳  {note}",
    ])
    return "\n".join(lines)


def run_test_mode() -> None:
    sample_setup = {
        "setup_valid": True,
        "strategy_name": "ICT Sweep + MSS/CISD + FVG",
        "symbol": "XAU/USD",
        "entry_tf": "15min",
        "candle_time_utc": "2026-12-22 12:30:00+00:00",
        "killzone": "NewYork",
        "direction": "SELL",
        "order_type": "SELL LIMIT",
        "entry": 3602.50,
        "stop_loss": 3609.20,
        "tp1": 3589.10,
        "tp2": 3560.00,
        "risk_points": 6.70,
        "rr_tp1": 2.0,
        "position_sizing": {"account_balance": 20000.0, "max_risk_pct": 0.45, "recommended_lot_size": 0.13, "est_dollar_risk": 87.10},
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
    chart_path = render_market_chart(h4, h1, ltf, result, bars_to_show=100)

    if not result.get("setup_valid"):
        print("No valid setup on this candle close — sending lossless PNG + status update to Telegram:")
        print(json.dumps(result, indent=2))
        status_msg = format_status_update(result, last_price)
        send_document(chart_path, caption=status_msg)
        return

    brief = explain_signal(result)
    send_document(
        chart_path,
        caption=f"<b>🟡 {result['strategy_name']} · {result.get('order_type', result['direction'])}</b>",
    )
    send_alert(brief)


if __name__ == "__main__":
    if "--test" in sys.argv:
        run_test_mode()
    else:
        run_live_scan(ignore_killzone=("--anytime" in sys.argv))
