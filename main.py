from __future__ import annotations
import sys
import json
from data_fetcher import fetch_closed_candles
from smc_engine import ENTRY_TF, analyze_setup
from ai_explainer import explain_signal
from notifier import send_alert


def run_test_mode() -> None:
    """Gemini தமிழ் விளக்கத்தை உடனே சோதிக்க ஒரு மாதிரி (Sample) JSON அனுப்பும்."""
    sample_setup = {
        "setup_valid": True,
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
        "swept_extreme": 3608.50,
        "h4_bias": {"bias": "BEARISH", "last_high": 3687.86, "last_low": 3628.54, "reason": "Body close broke below swing low"},
        "h1_bias": {"bias": "BEARISH", "last_high": 3630.03, "last_low": 3612.19, "reason": "Body close broke below swing low"},
        "fvg": {"type": "Bearish FVG", "low": 3600.00, "high": 3605.00, "ce": 3602.50, "time": "2026-12-22 12:30:00+00:00"},
    }
    print("Test Mode: Sample JSON அனுப்பி Gemini விளக்கத்தைச் சோதிக்கிறது...")
    brief = explain_signal(sample_setup)
    send_alert(brief)


def run_live_scan(ignore_killzone: bool = False) -> None:
    print(f"Fetching XAU/USD candles (4h, 1h, {ENTRY_TF})...")
    h4 = fetch_closed_candles("XAU/USD", "4h", outputsize=120)
    h1 = fetch_closed_candles("XAU/USD", "1h", outputsize=120)
    ltf = fetch_closed_candles("XAU/USD", ENTRY_TF, outputsize=150)

    result = analyze_setup(h4, h1, ltf, ignore_killzone=ignore_killzone)
    if not result.get("setup_valid"):
        print("No valid setup on this candle close:")
        print(json.dumps(result, indent=2))
        return

    brief = explain_signal(result)
    send_alert(brief)


if __name__ == "__main__":
    if "--test" in sys.argv:
        run_test_mode()
    else:
        run_live_scan(ignore_killzone=("--anytime" in sys.argv))
