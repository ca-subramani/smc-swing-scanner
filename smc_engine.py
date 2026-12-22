from __future__ import annotations
import json
import math
import os
import pandas as pd
from dotenv import load_dotenv
from data_fetcher import fetch_closed_candles

load_dotenv()

# === Core Settings ===
ENTRY_TF = "15min"
H4_CANDLES = 250
H1_CANDLES = 300
LTF_CANDLES = 400  # >150 candles (~4-6 full trading days on 15min, still 1 API call)

SWING_LEFT = 3
SWING_RIGHT = 3
ATR_PERIOD = 14
ATR_SL_BUFFER = 0.25
DISPLACEMENT_ATR_MULT = 1.2
EQ_LEVEL_ATR_TOL = 0.25
MIN_RR_TP1 = 2.0

# === Risk Management (<1% Daily Cap) ===
ACCOUNT_BALANCE = float(os.getenv("ACCOUNT_BALANCE") or "1000")
RISK_PER_TRADE_PCT = float(os.getenv("RISK_PER_TRADE_PCT") or "0.45")  # Max 2 trades = 0.90%/day

# === Strategy Toggles (True = Enabled, False = Disabled) ===
ENABLE_STRAT_SWEEP_MSS_FVG = True
ENABLE_STRAT_OB_MITIGATION = True
ENABLE_STRAT_ASIAN_JUDAS = True

# London & New York Killzones (UTC)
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


def prepare_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy().reset_index(drop=True)
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    for col in ("open", "high", "low", "close"):
        df[col] = df[col].astype(float)
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["atr"] = tr.rolling(ATR_PERIOD).mean().bfill()
    df["body"] = (df["close"] - df["open"]).abs()
    return df


def find_confirmed_swings(df: pd.DataFrame, left: int = 3, right: int = 3):
    """Non-repainting pivot highs/lows. Confirmed only at index = i + right."""
    highs, lows = [], []
    n = len(df)
    for i in range(left, n - right):
        h = df["high"].iloc[i]
        l = df["low"].iloc[i]
        left_h = df["high"].iloc[i - left : i].max()
        right_h = df["high"].iloc[i + 1 : i + right + 1].max()
        if h > left_h and h >= right_h:
            highs.append({"idx": i, "confirm_idx": i + right, "price": float(h), "time": str(df["datetime"].iloc[i])})

        left_l = df["low"].iloc[i - left : i].min()
        right_l = df["low"].iloc[i + 1 : i + right + 1].min()
        if l < left_l and l <= right_l:
            lows.append({"idx": i, "confirm_idx": i + right, "price": float(l), "time": str(df["datetime"].iloc[i])})
    return highs, lows


def has_local_fvg(df: pd.DataFrame, idx: int, direction: str) -> bool:
    """Checks if a displacement candle around idx created a 3-candle FVG."""
    for center in (idx, idx - 1, idx + 1):
        if center - 1 < 0 or center + 1 >= len(df):
            continue
        c1 = df.iloc[center - 1]
        c3 = df.iloc[center + 1]
        if direction == "BULLISH" and c3["low"] > c1["high"]:
            return True
        if direction == "BEARISH" and c3["high"] < c1["low"]:
            return True
    return False


def detect_market_structure(df: pd.DataFrame, left: int = 3, right: int = 3) -> dict:
    """Stateful, non-repainting BOS / CHoCH / MSS engine across the full candle window."""
    highs, lows = find_confirmed_swings(df, left, right)
    if len(highs) < 2 or len(lows) < 2:
        return {"bias": "NEUTRAL", "events": [], "highs": highs, "lows": lows}

    trend = "NEUTRAL"
    active_high = None
    active_low = None
    broken_high_idxs: set[int] = set()
    broken_low_idxs: set[int] = set()
    events = []

    h_ptr, l_ptr = 0, 0
    for i in range(len(df)):
        while h_ptr < len(highs) and highs[h_ptr]["confirm_idx"] <= i:
            active_high = highs[h_ptr]
            h_ptr += 1
        while l_ptr < len(lows) and lows[l_ptr]["confirm_idx"] <= i:
            active_low = lows[l_ptr]
            l_ptr += 1

        if not active_high or not active_low:
            continue

        close = float(df["close"].iloc[i])
        body = float(df["body"].iloc[i])
        atr = float(df["atr"].iloc[i]) or 1.0

        # Bullish break (strict candle body close above confirmed swing high)
        if close > active_high["price"] and active_high["idx"] not in broken_high_idxs:
            broken_high_idxs.add(active_high["idx"])
            displaced = (body >= atr * DISPLACEMENT_ATR_MULT) or has_local_fvg(df, i, "BULLISH")
            if trend == "BEARISH":
                ev_type = "MSS" if displaced else "CHoCH"
            else:
                ev_type = "BOS"
            trend = "BULLISH"
            events.append({
                "type": ev_type,
                "direction": "BUY",
                "bar_idx": i,
                "time": str(df["datetime"].iloc[i]),
                "broken_level": round(active_high["price"], 2),
                "close_price": round(close, 2),
                "displacement": displaced,
            })

        # Bearish break (strict candle body close below confirmed swing low)
        elif close < active_low["price"] and active_low["idx"] not in broken_low_idxs:
            broken_low_idxs.add(active_low["idx"])
            displaced = (body >= atr * DISPLACEMENT_ATR_MULT) or has_local_fvg(df, i, "BEARISH")
            if trend == "BULLISH":
                ev_type = "MSS" if displaced else "CHoCH"
            else:
                ev_type = "BOS"
            trend = "BEARISH"
            events.append({
                "type": ev_type,
                "direction": "SELL",
                "bar_idx": i,
                "time": str(df["datetime"].iloc[i]),
                "broken_level": round(active_low["price"], 2),
                "close_price": round(close, 2),
                "displacement": displaced,
            })

    # Active dealing range & Premium/Discount
    range_high = max(h["price"] for h in highs[-3:])
    range_low = min(l["price"] for l in lows[-3:])
    eq = (range_high + range_low) / 2.0
    last_close = float(df["close"].iloc[-1])
    pd_zone = "DISCOUNT" if last_close < eq else "PREMIUM"

    last_ev = events[-1] if events else None
    reason = (
        f"Latest {last_ev['type']} ({last_ev['direction']}) at {last_ev['broken_level']} "
        f"(close {last_ev['close_price']})"
        if last_ev
        else "No confirmed structure break"
    )

    return {
        "bias": trend,
        "last_high": round(highs[-1]["price"], 2),
        "last_low": round(lows[-1]["price"], 2),
        "dealing_range": {
            "high": round(range_high, 2),
            "low": round(range_low, 2),
            "equilibrium": round(eq, 2),
            "current_zone": pd_zone,
        },
        "latest_event": last_ev,
        "events": events[-6:],
        "highs": highs,
        "lows": lows,
        "reason": reason,
    }


def detect_liquidity_pools(df: pd.DataFrame, highs: list, lows: list) -> dict:
    """Maps Asian Range (00-07 UTC), PDH/PDL, and Equal Highs/Lows (EQH/EQL)."""
    atr = float(df["atr"].iloc[-1]) or 1.5
    tol = atr * EQ_LEVEL_ATR_TOL

    # 1. Equal Highs / Equal Lows
    eqh, eql = [], []
    recent_h = highs[-15:]
    for i in range(len(recent_h)):
        for j in range(i + 1, len(recent_h)):
            if recent_h[j]["idx"] - recent_h[i]["idx"] >= 4:
                if abs(recent_h[j]["price"] - recent_h[i]["price"]) <= tol:
                    eqh.append(round((recent_h[i]["price"] + recent_h[j]["price"]) / 2.0, 2))
    recent_l = lows[-15:]
    for i in range(len(recent_l)):
        for j in range(i + 1, len(recent_l)):
            if recent_l[j]["idx"] - recent_l[i]["idx"] >= 4:
                if abs(recent_l[j]["price"] - recent_l[i]["price"]) <= tol:
                    eql.append(round((recent_l[i]["price"] + recent_l[j]["price"]) / 2.0, 2))

    # 2. Asian Session Range (00:00 - 07:00 UTC on latest trading date)
    latest_date = df["datetime"].iloc[-1].date()
    asian_df = df[(df["datetime"].dt.date == latest_date) & (df["datetime"].dt.hour >= 0) & (df["datetime"].dt.hour < 7)]
    asian_high = round(float(asian_df["high"].max()), 2) if not asian_df.empty else None
    asian_low = round(float(asian_df["low"].min()), 2) if not asian_df.empty else None

    # 3. Previous Day High / Low (PDH / PDL)
    dates = sorted(df["datetime"].dt.date.unique())
    pdh, pdl = None, None
    if len(dates) >= 2:
        prev_df = df[df["datetime"].dt.date == dates[-2]]
        if not prev_df.empty:
            pdh = round(float(prev_df["high"].max()), 2)
            pdl = round(float(prev_df["low"].min()), 2)

    return {
        "asian_high": asian_high,
        "asian_low": asian_low,
        "pdh": pdh,
        "pdl": pdl,
        "eqh": sorted(set(eqh))[-3:],
        "eql": sorted(set(eql))[-3:],
    }


def detect_liquidity_sweep(df: pd.DataFrame, direction: str, pools: dict, highs: list, lows: list, lookback_bars: int = 16):
    """Detects a clean wick sweep of resting liquidity with a body close back inside."""
    start_idx = max(0, len(df) - lookback_bars)
    candidates: list[tuple[str, float]] = []

    if direction == "BUY":
        if pools["asian_low"] is not None:
            candidates.append(("Asian Low (SSL)", pools["asian_low"]))
        if pools["pdl"] is not None:
            candidates.append(("Previous Day Low (PDL)", pools["pdl"]))
        for lvl in pools["eql"]:
            candidates.append(("Equal Lows (EQL)", lvl))
        for sw in lows[-8:-1]:
            if sw["idx"] < start_idx:
                candidates.append(("Swing Low (SSL)", sw["price"]))

        for i in range(len(df) - 1, start_idx - 1, -1):
            c_low = float(df["low"].iloc[i])
            c_close = float(df["close"].iloc[i])
            latest_close = float(df["close"].iloc[-1])
            for label, lvl in candidates:
                if c_low < lvl and (c_close > lvl or latest_close > lvl):
                    return {
                        "pool": label,
                        "level": round(lvl, 2),
                        "swept_extreme": round(float(df["low"].iloc[i:].min()), 2),
                        "sweep_idx": i,
                        "time": str(df["datetime"].iloc[i]),
                    }
    else:
        if pools["asian_high"] is not None:
            candidates.append(("Asian High (BSL)", pools["asian_high"]))
        if pools["pdh"] is not None:
            candidates.append(("Previous Day High (PDH)", pools["pdh"]))
        for lvl in pools["eqh"]:
            candidates.append(("Equal Highs (EQH)", lvl))
        for sw in highs[-8:-1]:
            if sw["idx"] < start_idx:
                candidates.append(("Swing High (BSL)", sw["price"]))

        for i in range(len(df) - 1, start_idx - 1, -1):
            c_high = float(df["high"].iloc[i])
            c_close = float(df["close"].iloc[i])
            latest_close = float(df["close"].iloc[-1])
            for label, lvl in candidates:
                if c_high > lvl and (c_close < lvl or latest_close < lvl):
                    return {
                        "pool": label,
                        "level": round(lvl, 2),
                        "swept_extreme": round(float(df["high"].iloc[i:].max()), 2),
                        "sweep_idx": i,
                        "time": str(df["datetime"].iloc[i]),
                    }
    return None


def detect_cisd(df: pd.DataFrame, direction: str, sweep_idx: int) -> dict | None:
    """Change in State of Delivery: body close through the open of the consecutive opposing leg."""
    idx = sweep_idx
    if direction == "BUY":
        while idx > 0 and df["close"].iloc[idx] >= df["open"].iloc[idx] and idx >= sweep_idx - 2:
            idx -= 1
        if df["close"].iloc[idx] >= df["open"].iloc[idx]:
            return None
        first_idx = idx
        while first_idx > 0 and df["close"].iloc[first_idx - 1] < df["open"].iloc[first_idx - 1]:
            first_idx -= 1
        cisd_level = float(df["open"].iloc[first_idx])
        for j in range(sweep_idx, len(df)):
            if float(df["close"].iloc[j]) > cisd_level:
                return {"confirmed": True, "level": round(cisd_level, 2), "time": str(df["datetime"].iloc[j])}
    else:
        while idx > 0 and df["close"].iloc[idx] <= df["open"].iloc[idx] and idx >= sweep_idx - 2:
            idx -= 1
        if df["close"].iloc[idx] <= df["open"].iloc[idx]:
            return None
        first_idx = idx
        while first_idx > 0 and df["close"].iloc[first_idx - 1] > df["open"].iloc[first_idx - 1]:
            first_idx -= 1
        cisd_level = float(df["open"].iloc[first_idx])
        for j in range(sweep_idx, len(df)):
            if float(df["close"].iloc[j]) < cisd_level:
                return {"confirmed": True, "level": round(cisd_level, 2), "time": str(df["datetime"].iloc[j])}
    return None


def find_unmitigated_fvg_and_ifvg(df: pd.DataFrame, direction: str, max_bars_back: int = 35):
    """Finds the most recent unmitigated FVG and any inverted FVG (iFVG) in trade direction."""
    start = max(2, len(df) - max_bars_back)
    fvg, ifvg = None, None

    for i in range(len(df) - 1, start - 1, -1):
        c1, c3 = df.iloc[i - 2], df.iloc[i]
        after = df.iloc[i + 1 :]

        # Standard unmitigated FVG
        if fvg is None:
            if direction == "BUY" and c3["low"] > c1["high"]:
                low_b, high_b = float(c1["high"]), float(c3["low"])
                invalidated = (not after.empty) and bool((after["close"] < low_b).any())
                if not invalidated:
                    fvg = {
                        "type": "Bullish FVG",
                        "low": round(low_b, 2),
                        "high": round(high_b, 2),
                        "ce": round((low_b + high_b) / 2.0, 2),
                        "time": str(c3["datetime"]),
                    }
            elif direction == "SELL" and c3["high"] < c1["low"]:
                low_b, high_b = float(c3["high"]), float(c1["low"])
                invalidated = (not after.empty) and bool((after["close"] > high_b).any())
                if not invalidated:
                    fvg = {
                        "type": "Bearish FVG",
                        "low": round(low_b, 2),
                        "high": round(high_b, 2),
                        "ce": round((low_b + high_b) / 2.0, 2),
                        "time": str(c3["datetime"]),
                    }

        # Inverse FVG (opposing FVG broken by body close)
        if ifvg is None and not after.empty:
            if direction == "BUY" and c3["high"] < c1["low"]:
                low_b, high_b = float(c3["high"]), float(c1["low"])
                if bool((after["close"] > high_b).any()):
                    ifvg = {
                        "type": "Bullish iFVG",
                        "low": round(low_b, 2),
                        "high": round(high_b, 2),
                        "ce": round((low_b + high_b) / 2.0, 2),
                        "time": str(c3["datetime"]),
                    }
            elif direction == "SELL" and c3["low"] > c1["high"]:
                low_b, high_b = float(c1["high"]), float(c3["low"])
                if bool((after["close"] < low_b).any()):
                    ifvg = {
                        "type": "Bearish iFVG",
                        "low": round(low_b, 2),
                        "high": round(high_b, 2),
                        "ce": round((low_b + high_b) / 2.0, 2),
                        "time": str(c3["datetime"]),
                    }

        if fvg and ifvg:
            break
    return fvg, ifvg


def find_order_block(df: pd.DataFrame, direction: str, break_idx: int, lookback: int = 15):
    """Finds the last unmitigated opposing candle right before the BOS/CHoCH/MSS displacement leg."""
    start = max(0, break_idx - lookback)
    after = df.iloc[break_idx + 1 :]
    for i in range(break_idx - 1, start - 1, -1):
        c = df.iloc[i]
        if direction == "BUY" and c["close"] < c["open"]:
            ob_low, ob_high = float(c["low"]), float(c["high"])
            invalidated = (not after.empty) and bool((after["close"] < ob_low).any())
            if not invalidated:
                return {
                    "type": "Bullish OB",
                    "low": round(ob_low, 2),
                    "high": round(ob_high, 2),
                    "mean_threshold": round((ob_low + ob_high) / 2.0, 2),
                    "time": str(c["datetime"]),
                }
        elif direction == "SELL" and c["close"] > c["open"]:
            ob_low, ob_high = float(c["low"]), float(c["high"])
            invalidated = (not after.empty) and bool((after["close"] > ob_high).any())
            if not invalidated:
                return {
                    "type": "Bearish OB",
                    "low": round(ob_low, 2),
                    "high": round(ob_high, 2),
                    "mean_threshold": round((ob_low + ob_high) / 2.0, 2),
                    "time": str(c["datetime"]),
                }
    return None


def calc_ote_zone(direction: str, swing_low: float, swing_high: float) -> dict:
    rng = swing_high - swing_low
    if direction == "BUY":
        return {
            "fib_618": round(swing_high - rng * 0.618, 2),
            "sweet_spot_705": round(swing_high - rng * 0.705, 2),
            "fib_786": round(swing_high - rng * 0.786, 2),
        }
    return {
        "fib_618": round(swing_low + rng * 0.618, 2),
        "sweet_spot_705": round(swing_low + rng * 0.705, 2),
        "fib_786": round(swing_low + rng * 0.786, 2),
    }


def calculate_position_size(entry: float, sl: float) -> dict:
    """Standard XAU/USD (100 oz/lot) sizing rounded DOWN to keep risk strictly under cap."""
    risk_points = abs(entry - sl)
    max_dollar_risk = ACCOUNT_BALANCE * (RISK_PER_TRADE_PCT / 100.0)
    raw_lots = max_dollar_risk / (risk_points * 100.0) if risk_points > 0 else 0.0
    lots = math.floor(raw_lots * 100.0) / 100.0
    actual_dollar_risk = round(lots * risk_points * 100.0, 2)
    return {
        "account_balance": ACCOUNT_BALANCE,
        "max_risk_pct": RISK_PER_TRADE_PCT,
        "recommended_lot_size": lots,
        "est_dollar_risk": actual_dollar_risk,
    }


def build_trade_plan(direction: str, entry: float, sl_anchor: float, atr: float, h4_struct: dict) -> dict | None:
    if direction == "BUY":
        sl = round(sl_anchor - atr * ATR_SL_BUFFER, 2)
        risk = round(entry - sl, 2)
        if risk <= 0:
            return None
        tp1 = round(entry + risk * MIN_RR_TP1, 2)
        tp2 = round(max(h4_struct["last_high"], entry + risk * 3.0), 2)
    else:
        sl = round(sl_anchor + atr * ATR_SL_BUFFER, 2)
        risk = round(sl - entry, 2)
        if risk <= 0:
            return None
        tp1 = round(entry - risk * MIN_RR_TP1, 2)
        tp2 = round(min(h4_struct["last_low"], entry - risk * 3.0), 2)

    return {
        "entry": round(entry, 2),
        "stop_loss": sl,
        "tp1": tp1,
        "tp2": tp2,
        "risk_points": risk,
        "rr_tp1": MIN_RR_TP1,
        "position_sizing": calculate_position_size(entry, sl),
    }


def analyze_setup(
    h4: pd.DataFrame,
    h1: pd.DataFrame,
    ltf: pd.DataFrame,
    ignore_killzone: bool = False,
) -> dict:
    h4 = prepare_df(h4)
    h1 = prepare_df(h1)
    ltf = prepare_df(ltf)

    latest_ts = ltf["datetime"].iloc[-1]
    killzone = get_active_killzone(latest_ts)

    result = {
        "setup_valid": False,
        "symbol": "XAU/USD",
        "entry_tf": ENTRY_TF,
        "candles_analyzed": {"4h": len(h4), "1h": len(h1), ENTRY_TF: len(ltf)},
        "candle_time_utc": str(latest_ts),
        "killzone": killzone or "Outside Killzone",
    }

    if not killzone and not ignore_killzone:
        result["note"] = "Not inside London (07-10 UTC) or NY (12-15 UTC) Killzone."
        return result

    h4_s = detect_market_structure(h4, SWING_LEFT, SWING_RIGHT)
    h1_s = detect_market_structure(h1, SWING_LEFT, SWING_RIGHT)
    ltf_s = detect_market_structure(ltf, SWING_LEFT, SWING_RIGHT)

    result["h4_bias"] = {"bias": h4_s["bias"], "last_high": h4_s.get("last_high"), "last_low": h4_s.get("last_low"), "reason": h4_s.get("reason")}
    result["h1_bias"] = {"bias": h1_s["bias"], "last_high": h1_s.get("last_high"), "last_low": h1_s.get("last_low"), "reason": h1_s.get("reason")}

    if h4_s["bias"] == "BULLISH" and h1_s["bias"] == "BULLISH":
        direction = "BUY"
    elif h4_s["bias"] == "BEARISH" and h1_s["bias"] == "BEARISH":
        direction = "SELL"
    else:
        result["note"] = "HTF (4H/1H) bias not aligned."
        return result

    # Premium / Discount filter on 1H dealing range
    pd_zone = h1_s["dealing_range"]["current_zone"]
    in_valid_pd = (direction == "BUY" and pd_zone == "DISCOUNT") or (direction == "SELL" and pd_zone == "PREMIUM")

    pools = detect_liquidity_pools(ltf, ltf_s["highs"], ltf_s["lows"])
    sweep = detect_liquidity_sweep(ltf, direction, pools, ltf_s["highs"], ltf_s["lows"], lookback_bars=18)
    fvg, ifvg = find_unmitigated_fvg_and_ifvg(ltf, direction, max_bars_back=35)

    # Check if a fresh BOS/CHoCH/MSS occurred in our direction within last 12 bars
    recent_break = None
    for ev in reversed(ltf_s["events"]):
        if ev["direction"] == direction and (len(ltf) - 1 - ev["bar_idx"]) <= 12:
            recent_break = ev
            break

    cisd = detect_cisd(ltf, direction, sweep["sweep_idx"]) if sweep else None
    ob = find_order_block(ltf, direction, recent_break["bar_idx"]) if recent_break else None
    atr = float(ltf["atr"].iloc[-1]) or 1.5
    ote = calc_ote_zone(direction, ltf_s["dealing_range"]["low"], ltf_s["dealing_range"]["high"])

    # Evaluate enabled strategies (highest priority wins to avoid risk overlap)
    triggered = []

    # Strategy 1: Sweep + MSS/BOS + Unmitigated FVG/iFVG + Premium/Discount
    if ENABLE_STRAT_SWEEP_MSS_FVG and sweep and recent_break and (fvg or ifvg) and in_valid_pd:
        pd_array = fvg or ifvg
        plan = build_trade_plan(direction, pd_array["ce"], sweep["swept_extreme"], atr, h4_s)
        if plan:
            triggered.append(("ICT Sweep + MSS/BOS + FVG", pd_array, plan))

    # Strategy 2: Displacement BOS/MSS + Order Block Mitigation
    if ENABLE_STRAT_OB_MITIGATION and recent_break and recent_break["displacement"] and ob and in_valid_pd:
        sl_anchor = ob["low"] if direction == "BUY" else ob["high"]
        plan = build_trade_plan(direction, ob["mean_threshold"], sl_anchor, atr, h4_s)
        if plan:
            triggered.append(("SMC Displacement + Order Block", ob, plan))

    # Strategy 3: Asian Range Judas Sweep + CISD/MSS + FVG/OB
    if ENABLE_STRAT_ASIAN_JUDAS and sweep and "Asian" in sweep["pool"] and (cisd or recent_break) and (fvg or ob):
        anchor_zone = fvg or ob
        entry_px = anchor_zone.get("ce") or anchor_zone.get("mean_threshold")
        plan = build_trade_plan(direction, entry_px, sweep["swept_extreme"], atr, h4_s)
        if plan:
            triggered.append(("ICT Asian Range Judas Sweep", anchor_zone, plan))

    if not triggered:
        result["diagnostics"] = {
            "direction": direction,
            "h1_pd_zone": pd_zone,
            "valid_pd_zone": in_valid_pd,
            "liquidity_pools": pools,
            "sweep_found": bool(sweep),
            "ltf_structure_break": recent_break["type"] if recent_break else None,
            "cisd_confirmed": bool(cisd),
            "fvg_found": bool(fvg),
            "ifvg_found": bool(ifvg),
            "ob_found": bool(ob),
        }
        result["note"] = "Waiting for full textbook confluence (strict no-shortcut filter)."
        return result

    strat_name, entry_pd_array, plan = triggered[0]
    result.update({
        "setup_valid": True,
        "strategy_name": strat_name,
        "all_matching_strategies": [t[0] for t in triggered],
        "direction": direction,
        **plan,
        "h1_dealing_range": h1_s["dealing_range"],
        "ote_zone": ote,
        "liquidity_sweep": sweep,
        "ltf_structure_event": recent_break,
        "cisd": cisd,
        "entry_pd_array": entry_pd_array,
        "fvg": fvg,
        "ifvg": ifvg,
        "order_block": ob,
    })
    return result


if __name__ == "__main__":
    print(f"Fetching XAU/USD candles (4h={H4_CANDLES}, 1h={H1_CANDLES}, {ENTRY_TF}={LTF_CANDLES})...")
    h4 = fetch_closed_candles("XAU/USD", "4h", outputsize=H4_CANDLES)
    h1 = fetch_closed_candles("XAU/USD", "1h", outputsize=H1_CANDLES)
    ltf = fetch_closed_candles("XAU/USD", ENTRY_TF, outputsize=LTF_CANDLES)

    output = analyze_setup(h4, h1, ltf, ignore_killzone=True)
    print("\n=== FULL SMC/ICT ENGINE OUTPUT ===")
    print(json.dumps(output, indent=2))
