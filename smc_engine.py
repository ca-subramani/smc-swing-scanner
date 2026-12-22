from __future__ import annotations
import json
import pandas as pd
from data_fetcher import fetch_closed_candles

# === மாற்றக்கூடிய அமைப்புகள் (Settings) ===
ENTRY_TF = "15min"  # "5min" அல்லது "15min" என மாற்றிக்கொள்ளலாம்
SWING_LOOKBACK = 3  # Pivot High/Low கணக்கிட
ATR_PERIOD = 14
ATR_SL_BUFFER = 0.25  # Stop Loss-க்குச் சிறிய பாதுகாப்பு இடைவெளி
MIN_RR_TP1 = 2.0  # TP1 குறைந்தபட்சம் 1:2 Risk:Reward

# London & New York Killzones (UTC நேரம்)
KILLZONES_UTC = [
    ("London", 7, 10),    # 12:30 PM – 3:30 PM IST
    ("NewYork", 12, 15),  # 5:30 PM – 8:30 PM IST
]


def get_active_killzone(ts: pd.Timestamp) -> str | None:
    hour = ts.hour
    for name, start_h, end_h in KILLZONES_UTC:
        if start_h <= hour < end_h:
            return name
    return None


def add_atr(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    df = df.copy()
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["atr"] = tr.rolling(period).mean()
    return df


def find_swings(df: pd.DataFrame, lookback: int = 3):
    """Returns lists of confirmed (index, price) for swing highs and swing lows."""
    highs, lows = [], []
    for i in range(lookback, len(df) - lookback):
        h_window = df["high"].iloc[i - lookback : i + lookback + 1]
        l_window = df["low"].iloc[i - lookback : i + lookback + 1]
        if df["high"].iloc[i] == h_window.max():
            highs.append((i, float(df["high"].iloc[i])))
        if df["low"].iloc[i] == l_window.min():
            lows.append((i, float(df["low"].iloc[i])))
    return highs, lows


def get_htf_bias(df: pd.DataFrame) -> dict:
    """Body-close BOS/CHoCH மூலம் 4H அல்லது 1H Bias கண்டுபிடிக்கும்."""
    highs, lows = find_swings(df, lookback=3)
    if not highs or not lows:
        return {
            "bias": "NEUTRAL",
            "last_high": None,
            "last_low": None,
            "reason": "Not enough swings",
        }

    last_high = highs[-1][1]
    last_low = lows[-1][1]
    latest_close = float(df["close"].iloc[-1])

    if latest_close > last_high:
        bias = "BULLISH"
        reason = f"Body close ({latest_close:.2f}) broke above swing high ({last_high:.2f})"
    elif latest_close < last_low:
        bias = "BEARISH"
        reason = f"Body close ({latest_close:.2f}) broke below swing low ({last_low:.2f})"
    else:
        if len(highs) >= 2 and len(lows) >= 2:
            if highs[-1][1] > highs[-2][1] and lows[-1][1] > lows[-2][1]:
                bias = "BULLISH"
                reason = "Higher Highs & Higher Lows structure"
            elif highs[-1][1] < highs[-2][1] and lows[-1][1] < lows[-2][1]:
                bias = "BEARISH"
                reason = "Lower Highs & Lower Lows structure"
            else:
                bias = "NEUTRAL"
                reason = "Range / mixed structure"
        else:
            bias = "NEUTRAL"
            reason = "Insufficient swing structure"

    return {
        "bias": bias,
        "last_high": round(last_high, 2),
        "last_low": round(last_low, 2),
        "reason": reason,
    }


def find_recent_fvg(df: pd.DataFrame, direction: str, max_bars_back: int = 12):
    """கடைசி 12 LTF candles-க்குள் உருவான unmitigated 3-candle FVG-ஐத் தேடும்."""
    start = max(2, len(df) - max_bars_back)
    for i in range(len(df) - 1, start - 1, -1):
        c1 = df.iloc[i - 2]
        c3 = df.iloc[i]
        if direction == "BUY":
            if float(c3["low"]) > float(c1["high"]):
                low_b, high_b = float(c1["high"]), float(c3["low"])
                ce = (low_b + high_b) / 2.0
                return {
                    "type": "Bullish FVG",
                    "low": round(low_b, 2),
                    "high": round(high_b, 2),
                    "ce": round(ce, 2),
                    "time": str(c3["datetime"]),
                }
        else:
            if float(c3["high"]) < float(c1["low"]):
                low_b, high_b = float(c3["high"]), float(c1["low"])
                ce = (low_b + high_b) / 2.0
                return {
                    "type": "Bearish FVG",
                    "low": round(low_b, 2),
                    "high": round(high_b, 2),
                    "ce": round(ce, 2),
                    "time": str(c3["datetime"]),
                }
    return None


def analyze_setup(
    h4: pd.DataFrame,
    h1: pd.DataFrame,
    ltf: pd.DataFrame,
    ignore_killzone: bool = False,
) -> dict:
    ltf = add_atr(ltf, ATR_PERIOD)
    latest_ts = ltf["datetime"].iloc[-1]
    killzone = get_active_killzone(latest_ts)

    result = {
        "setup_valid": False,
        "symbol": "XAU/USD",
        "entry_tf": ENTRY_TF,
        "candle_time_utc": str(latest_ts),
        "killzone": killzone or "Outside Killzone",
    }

    if not killzone and not ignore_killzone:
        result["note"] = "Not inside London (07-10 UTC) or NY (12-15 UTC) Killzone."
        return result

    h4_info = get_htf_bias(h4)
    h1_info = get_htf_bias(h1)
    result["h4_bias"] = h4_info
    result["h1_bias"] = h1_info

    if h4_info["bias"] == "BULLISH" and h1_info["bias"] == "BULLISH":
        direction = "BUY"
    elif h4_info["bias"] == "BEARISH" and h1_info["bias"] == "BEARISH":
        direction = "SELL"
    else:
        result["note"] = "HTF (4H/1H) bias not aligned."
        return result

    highs, lows = find_swings(ltf, lookback=SWING_LOOKBACK)
    if len(highs) < 2 or len(lows) < 2:
        result["note"] = "Not enough LTF swings."
        return result

    recent = ltf.tail(10)
    atr = float(ltf["atr"].iloc[-1])
    if pd.isna(atr) or atr == 0:
        atr = 1.5

    if direction == "BUY":
        prev_low = lows[-2][1]
        prev_high = highs[-1][1]
        swept = bool(
            (recent["low"] < prev_low).any()
            and (recent["close"].iloc[-1] > prev_low)
        )
        structure_break = bool(recent["close"].iloc[-1] > prev_high)
        swept_wick = float(recent["low"].min())
        fvg = find_recent_fvg(ltf, "BUY")

        if not (swept and structure_break and fvg):
            result["note"] = (
                f"BUY checks -> Sweep: {swept}, BOS/CHoCH: {structure_break}, FVG: {bool(fvg)}"
            )
            return result

        entry = fvg["ce"]
        sl = round(swept_wick - (atr * ATR_SL_BUFFER), 2)
        risk = entry - sl
        if risk <= 0:
            result["note"] = "Invalid SL distance."
            return result

        tp1 = round(entry + (risk * MIN_RR_TP1), 2)
        tp2 = round(h4_info["last_high"], 2)

    else:
        prev_high = highs[-2][1]
        prev_low = lows[-1][1]
        swept = bool(
            (recent["high"] > prev_high).any()
            and (recent["close"].iloc[-1] < prev_high)
        )
        structure_break = bool(recent["close"].iloc[-1] < prev_low)
        swept_wick = float(recent["high"].max())
        fvg = find_recent_fvg(ltf, "SELL")

        if not (swept and structure_break and fvg):
            result["note"] = (
                f"SELL checks -> Sweep: {swept}, BOS/CHoCH: {structure_break}, FVG: {bool(fvg)}"
            )
            return result

        entry = fvg["ce"]
        sl = round(swept_wick + (atr * ATR_SL_BUFFER), 2)
        risk = sl - entry
        if risk <= 0:
            result["note"] = "Invalid SL distance."
            return result

        tp1 = round(entry - (risk * MIN_RR_TP1), 2)
        tp2 = round(h4_info["last_low"], 2)

    result.update({
        "setup_valid": True,
        "direction": direction,
        "entry": round(entry, 2),
        "stop_loss": sl,
        "tp1": tp1,
        "tp2": tp2,
        "risk_points": round(risk, 2),
        "rr_tp1": MIN_RR_TP1,
        "fvg": fvg,
        "swept_extreme": round(swept_wick, 2),
    })
    return result


if __name__ == "__main__":
    print(f"Fetching XAU/USD candles (4h, 1h, {ENTRY_TF})...")
    h4 = fetch_closed_candles("XAU/USD", "4h", outputsize=120)
    h1 = fetch_closed_candles("XAU/USD", "1h", outputsize=120)
    ltf = fetch_closed_candles("XAU/USD", ENTRY_TF, outputsize=150)

    output = analyze_setup(h4, h1, ltf, ignore_killzone=True)
    print("\n=== SMC ENGINE OUTPUT ===")
    print(json.dumps(output, indent=2))
