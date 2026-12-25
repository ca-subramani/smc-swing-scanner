from __future__ import annotations
import html
import sys
import json
from data_fetcher import fetch_closed_candles
from smc_engine import (
    ENTRY_TF,
    H4_CANDLES,
    H1_CANDLES,
    LTF_CANDLES,
    ENABLE_STRAT_BRO,
    analyze_setup,
    evaluate_bro_strategy,
)
from ai_explainer import explain_signal
from notifier import send_alert, send_document
from chart_renderer import render_market_chart, render_bro_chart

DIVIDER = "────────────────────"


def _fmt_price(val: float | int | None) -> str:
    """Formats numeric price levels consistently to 2 decimals."""
    if val is None:
        return "-"
    try:
        return f"{float(val):.2f}"
    except (TypeError, ValueError):
        return str(val)


def _fmt_levels(levels: list | None) -> str:
    """Formats up to 2 recent liquidity levels cleanly without list brackets."""
    if not levels:
        return "-"
    return ", ".join(f"{float(x):.2f}" for x in levels[-2:])


def _bias_icon(bias: str | None) -> str:
    if bias == "BULLISH":
        return "▲"
    if bias == "BEARISH":
        return "▼"
    return "●"


def format_status_update(result: dict, last_price: float) -> str:
    """Spacious, single-column Telegram HTML card with blank line spacing and vector symbols."""
    h4 = result.get("h4_bias") or {}
    h1 = result.get("h1_bias") or {}
    diag = result.get("diagnostics") or {}
    pools = diag.get("liquidity_pools") or {}

    tf = result.get("entry_tf", "15min").replace("min", "M").upper()
    ts = result.get("candle_time_utc", "")[11:16] or "--:--"
    raw_session = result.get("killzone", "N/A")
    session = "New York" if raw_session == "NewYork" else raw_session

    lines = [
        f"<b>◈  XAU/USD  ·  {tf} SCAN</b>",
        "",
        "<pre>"
        f"Price    =  {last_price:.2f}\n\n"
        f"Session  =  {html.escape(session)}\n\n"
        f"Time     =  {ts} UTC"
        "</pre>",
    ]

    if not h4 and not h1:
        lines.extend([
            "",
            DIVIDER,
            "",
            "<b>▸  KILLZONE SCHEDULE (IST)</b>",
            "",
            "<pre>"
            "London   =  12:30 – 3:30 PM\n\n"
            "New York =  5:30 – 8:30 PM"
            "</pre>",
            "",
            DIVIDER,
            "",
            "<b>▸  STATUS</b>",
            "",
            "❚❚  Scanner on standby until next Killzone.",
        ])
        return "\n".join(lines)

    h4_bias = h4.get("bias", "NEUTRAL")
    h1_bias = h1.get("bias", "NEUTRAL")
    zone = diag.get("h1_pd_zone", "N/A")
    zone_tag = "Valid ✓" if diag.get("valid_pd_zone") else "Wait"

    lines.extend([
        "",
        DIVIDER,
        "",
        "<b>▸  MARKET STRUCTURE</b>",
        "",
        "<pre>"
        f"4H Bias  =  {_bias_icon(h4_bias)} {h4_bias}\n\n"
        f"4H Range =  {_fmt_price(h4.get('last_low'))} – {_fmt_price(h4.get('last_high'))}\n\n"
        f"1H Bias  =  {_bias_icon(h1_bias)} {h1_bias}\n\n"
        f"1H Range =  {_fmt_price(h1.get('last_low'))} – {_fmt_price(h1.get('last_high'))}\n\n"
        f"1H Zone  =  {zone} ({zone_tag})"
        "</pre>",
    ])

    if diag:
        brk = diag.get("ltf_structure_break") or "None"
        has_mss = brk in ("MSS", "iMSS")
        has_choch = brk in ("CHoCH", "iCHoCH")
        has_bos = brk == "BOS"

        mss_s = "✓" if has_mss else "✕"
        choch_s = "✓" if has_choch else "✕"
        bos_s = "✓" if has_bos else "✕"
        cisd_s = "✓" if diag.get("cisd_confirmed") else "✕"
        sweep_s = "✓" if diag.get("sweep_found") else "✕"
        ob_s = "✓" if diag.get("ob_found") else "✕"
        fvg_s = "✓" if diag.get("fvg_found") else "✕"
        ifvg_s = "✓" if diag.get("ifvg_found") else "✕"

        lines.extend([
            "",
            DIVIDER,
            "",
            "<b>▸  SMC / ICT CHECKLIST</b>",
            "",
            "<pre>"
            f"Break    =  {brk}\n\n"
            f"MSS      =  {mss_s}\n\n"
            f"CHoCH    =  {choch_s}\n\n"
            f"BOS      =  {bos_s}\n\n"
            f"CISD     =  {cisd_s}\n\n"
            f"Sweep    =  {sweep_s}\n\n"
            f"OB       =  {ob_s}\n\n"
            f"FVG      =  {fvg_s}\n\n"
            f"iFVG     =  {ifvg_s}"
            "</pre>",
            "",
            DIVIDER,
            "",
            "<b>▸  LIQUIDITY POOLS</b>",
            "",
            "<pre>"
            f"Asian H  =  {_fmt_price(pools.get('asian_high'))}\n\n"
            f"Asian L  =  {_fmt_price(pools.get('asian_low'))}\n\n"
            f"PDH      =  {_fmt_price(pools.get('pdh'))}\n\n"
            f"PDL      =  {_fmt_price(pools.get('pdl'))}\n\n"
            f"EQH      =  {_fmt_levels(pools.get('eqh'))}\n\n"
            f"EQL      =  {_fmt_levels(pools.get('eql'))}"
            "</pre>",
        ])

    note = html.escape(result.get("note", "Waiting for full textbook confluence."))
    lines.extend([
        "",
        DIVIDER,
        "",
        "<b>▸  STATUS</b>",
        "",
        f"◎  {note}",
    ])
    return "\n".join(lines)


def format_bro_alert(bro: dict) -> str:
    """Spacious, single-column Telegram HTML alert for BRO Strategy with Killzone status."""
    ts = (bro.get("candle_time_utc") or "")[11:16] or "--:--"
    price = _fmt_price(bro.get("price"))
    bias = html.escape(bro.get("bias", "● NEUTRAL"))
    raw_kz = bro.get("killzone")
    if raw_kz == "NewYork":
        session = "New York"
        kz_status = "YES ✓ (New York)"
    elif raw_kz == "London":
        session = "London"
        kz_status = "YES ✓ (London)"
    else:
        session = "Outside Killzone"
        kz_status = "NO (Outside Killzone)"

    event_lines = [
        f"{html.escape(e['label'])}  =  ✓ ({_fmt_price(e['price'])})"
        for e in (bro.get("events") or [])
    ]
    events_block = "\n\n".join(event_lines) if event_lines else "None"

    return "\n".join([
        "<b>◈  XAU/USD  ·  BRO STRATEGY</b>",
        "",
        "<pre>"
        f"Price    =  {price}\n\n"
        f"Bias     =  {bias}\n\n"
        f"Session  =  {html.escape(session)}\n\n"
        f"Killzone =  {html.escape(kz_status)}\n\n"
        f"Time     =  {ts} UTC"
        "</pre>",
        "",
        DIVIDER,
        "",
        "<b>▸  1H LEVEL EVENTS (15M)</b>",
        "",
        f"<pre>{events_block}</pre>",
        "",
        DIVIDER,
        "",
        "<b>▸  STATUS</b>",
        "",
        "◎  Event Confirmed",
    ])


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
    print(f"Fetching XAU/USD candles (1h={H1_CANDLES}, {ENTRY_TF}={LTF_CANDLES})...")
    h1 = fetch_closed_candles("XAU/USD", "1h", outputsize=H1_CANDLES)
    ltf = fetch_closed_candles("XAU/USD", ENTRY_TF, outputsize=LTF_CANDLES)

    # BRO Strategy only: watch 1H levels on every 15M candle close (other Telegram alerts disabled)
    if ENABLE_STRAT_BRO:
        bro = evaluate_bro_strategy(h1, ltf)
        if bro.get("triggered"):
            bro_chart_path = render_bro_chart(h1, ltf, bro, bars_to_show=100)
            bro_msg = format_bro_alert(bro)
            print("BRO Strategy triggered — sending lossless PNG + alert to Telegram:")
            print(json.dumps(bro, indent=2))
            send_document(bro_chart_path, caption=bro_msg)
        else:
            print("BRO Strategy: No 1H level close or sweep on this 15M candle.")
        return

    print("BRO Strategy is disabled; no Telegram notifications sent.")


if __name__ == "__main__":
    if "--test" in sys.argv:
        run_test_mode()
    else:
        run_live_scan(ignore_killzone=("--anytime" in sys.argv))
