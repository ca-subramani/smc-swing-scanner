from __future__ import annotations
import json
import math
import os
from zoneinfo import ZoneInfo
import pandas as pd
from dotenv import load_dotenv
from data_fetcher import fetch_closed_candles

load_dotenv()

# === Core Settings ===
ENTRY_TF = "15min"
H4_CANDLES = 250
H1_CANDLES = 300
LTF_CANDLES = 400  # ~4-6 full trading days on 15min (1 API call)

SWING_LEFT = 3
SWING_RIGHT = 3
ATR_PERIOD = 14
ATR_SL_BUFFER = 0.25
DISPLACEMENT_ATR_MULT = 1.15
DISPLACEMENT_BODY_RATIO = 0.60  # Solid body >= 60% of candle range (rejects rejection wicks)
MIN_FVG_ATR_MULT = 0.25         # Filter out Gold spread micro-gaps
MIN_SWEEP_ATR_MULT = 0.05       # Minimum wick depth past liquidity pool (prevents 1-cent feed noise)
EQ_LEVEL_ATR_TOL = 0.25
OB_MAX_SPIKE_ATR_MULT = 2.50    # Reject extreme news-spike candles as OBs (LuxAlgo volatility guard)
MIN_SL_ATR_MULT = 0.50          # Prevent spread-kill ultra-tight SLs
MAX_SL_ATR_MULT = 3.50          # Skip runaway news-spike SLs
MIN_SL_POINTS = 1.50            # Absolute minimum SL in Gold dollars ($1.50)
MIN_RR_TP1 = 2.0

# === Risk Management (<1% Daily Cap on $20,000 Account) ===
ACCOUNT_BALANCE = float(os.getenv("ACCOUNT_BALANCE") or "20000")
RISK_PER_TRADE_PCT = float(os.getenv("RISK_PER_TRADE_PCT") or "0.45")  # Max 2 trades = 0.90%/day
MIN_LOT_SIZE = 0.01
REJECT_IF_BELOW_MIN_LOT = True

# === Strategy Toggles (True = Enabled, False = Disabled) ===
ENABLE_STRAT_SWEEP_MSS_FVG = False
ENABLE_STRAT_OB_MITIGATION = False
ENABLE_STRAT_ASIAN_JUDAS = False
ENABLE_STRAT_BRO = True

# === BRO Strategy Settings (1H Levels -> 15M Watch, mirrored from Pine Script) ===
BRO_SWING_OB_LEN = 50
BRO_MAX_SWING_OBS = 3
BRO_MAX_SWING_FVGS = 3
BRO_FVG_MIN_ATR_MULT = 0.5
BRO_LIQ_SWING_LEN = 20
BRO_MAX_LIQ_LEVELS = 3

# DST-proof ICT Killzones in New York local time (auto-adjusts EST/EDT year-round)
try:
    NY_TZ = ZoneInfo("America/New_York")
except Exception:
    NY_TZ = None

KILLZONES_NY = [
    ("London", 2, 5),     # 02:00-05:00 NY (07-10 UTC winter / 06-09 UTC summer)
    ("NewYork", 7, 10),   # 07:00-10:00 NY (12-15 UTC winter / 11-14 UTC summer)
]


def get_active_killzone(ts: pd.Timestamp) -> str | None:
    if NY_TZ is not None:
        hour = ts.tz_convert(NY_TZ).hour
        zones = KILLZONES_NY
    else:
        hour = ts.hour
        zones = [("London", 7, 10), ("NewYork", 12, 15)]
    for name, start_h, end_h in zones:
        if start_h <= hour < end_h:
            return name
    return None


def prepare_df(df: pd.DataFrame) -> pd.DataFrame:
    """Sanitizes API candles: chronological sort, dedupe, numeric cast, Wilder's RMA ATR."""
    df = df.copy()
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    for col in ("open", "high", "low", "close"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["datetime", "open", "high", "low", "close"])
    df = df.drop_duplicates(subset=["datetime"], keep="last")
    df = df.sort_values("datetime").reset_index(drop=True)

    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    # Wilder's RMA ATR (matches TradingView ta.atr(14) with zero lookahead)
    df["atr"] = tr.ewm(alpha=1.0 / ATR_PERIOD, adjust=False).mean()
    df["body"] = (df["close"] - df["open"]).abs()
    df["range"] = (df["high"] - df["low"]).replace(0.0, 1e-9)
    df["body_ratio"] = df["body"] / df["range"]
    return df


def find_confirmed_swings(df: pd.DataFrame, left: int = 3, right: int = 3):
    """Non-repainting pivot highs/lows. Confirmed strictly at index = i + right."""
    highs, lows = [], []
    n = len(df)
    for i in range(left, n - right):
        h = float(df["high"].iloc[i])
        l = float(df["low"].iloc[i])
        left_h = float(df["high"].iloc[i - left : i].max())
        right_h = float(df["high"].iloc[i + 1 : i + right + 1].max())
        if h > left_h and h >= right_h:
            highs.append({"idx": i, "confirm_idx": i + right, "price": h, "time": str(df["datetime"].iloc[i])})

        left_l = float(df["low"].iloc[i - left : i].min())
        right_l = float(df["low"].iloc[i + 1 : i + right + 1].min())
        if l < left_l and l <= right_l:
            lows.append({"idx": i, "confirm_idx": i + right, "price": l, "time": str(df["datetime"].iloc[i])})
    return highs, lows


def has_local_fvg(df: pd.DataFrame, idx: int, direction: str) -> bool:
    """Strictly causal FVG check: inspects 3-candle FVGs completed ON or BEFORE bar idx with directional C2."""
    atr = float(df["atr"].iloc[idx]) or 1.0
    min_gap = atr * MIN_FVG_ATR_MULT
    for c3_idx in (idx, idx - 1):
        if c3_idx < 2:
            continue
        c1 = df.iloc[c3_idx - 2]
        c2 = df.iloc[c3_idx - 1]
        c3 = df.iloc[c3_idx]
        if direction == "BULLISH":
            if c2["close"] > c2["open"] and (float(c3["low"]) - float(c1["high"])) >= min_gap:
                return True
        elif direction == "BEARISH":
            if c2["close"] < c2["open"] and (float(c1["low"]) - float(c3["high"])) >= min_gap:
                return True
    return False


def is_displacement_candle(df: pd.DataFrame, idx: int, direction: str) -> bool:
    """Textbook ICT displacement: strong solid body dominance (>=60% of range & >=1.15 ATR) OR clean FVG."""
    c = df.iloc[idx]
    body = float(c["body"])
    body_ratio = float(c["body_ratio"])
    atr = float(c["atr"]) or 1.0
    correct_dir = (c["close"] > c["open"]) if direction == "BULLISH" else (c["close"] < c["open"])
    strong_body = correct_dir and (body >= atr * DISPLACEMENT_ATR_MULT) and (body_ratio >= DISPLACEMENT_BODY_RATIO)
    return strong_body or has_local_fvg(df, idx, direction)


def detect_market_structure(df: pd.DataFrame, left: int = 3, right: int = 3) -> dict:
    """
    Textbook Non-Repainting BOS / CHoCH / MSS Engine.
    Separates External Swing Structure (Strong/Weak Highs & Lows) from Internal Pullback Shifts (iMSS/iCHoCH).
    """
    highs, lows = find_confirmed_swings(df, left, right)
    if len(highs) < 2 or len(lows) < 2:
        return {"bias": "NEUTRAL", "events": [], "internal_events": [], "highs": highs, "lows": lows}

    trend = "NEUTRAL"
    active_high = None       # Latest confirmed pivot high (internal)
    active_low = None        # Latest confirmed pivot low (internal)
    protected_low = None     # Strong Low (BULLISH) — broken only by true CHoCH/MSS
    protected_high = None    # Strong High (BEARISH) — broken only by true CHoCH/MSS
    weak_high = None         # Highest confirmed high of current bullish leg (true BOS target)
    weak_low = None          # Lowest confirmed low of current bearish leg (true BOS target)

    broken_ext_highs: set[int] = set()
    broken_ext_lows: set[int] = set()
    broken_int_highs: set[int] = set()
    broken_int_lows: set[int] = set()

    events = []
    internal_events = []

    h_ptr, l_ptr = 0, 0
    for i in range(len(df)):
        while h_ptr < len(highs) and highs[h_ptr]["confirm_idx"] <= i:
            cand_h = highs[h_ptr]
            active_high = cand_h
            if trend == "BULLISH":
                if weak_high is None or cand_h["price"] > weak_high["price"]:
                    weak_high = cand_h
            h_ptr += 1

        while l_ptr < len(lows) and lows[l_ptr]["confirm_idx"] <= i:
            cand_l = lows[l_ptr]
            active_low = cand_l
            if trend == "BEARISH":
                if weak_low is None or cand_l["price"] < weak_low["price"]:
                    weak_low = cand_l
            l_ptr += 1

        if not active_high or not active_low:
            continue

        close = float(df["close"].iloc[i])

        if trend == "BEARISH":
            ext_bull_target = protected_high if protected_high is not None else active_high
            ext_bear_target = weak_low if weak_low is not None else active_low
        elif trend == "BULLISH":
            ext_bull_target = weak_high if weak_high is not None else active_high
            ext_bear_target = protected_low if protected_low is not None else active_low
        else:
            ext_bull_target = active_high
            ext_bear_target = active_low

        # 1. External Bullish Break (True BOS or CHoCH/MSS)
        if close > ext_bull_target["price"] and ext_bull_target["idx"] not in broken_ext_highs:
            broken_ext_highs.add(ext_bull_target["idx"])
            broken_int_highs.add(ext_bull_target["idx"])
            displaced = is_displacement_candle(df, i, "BULLISH")
            ev_type = ("MSS" if displaced else "CHoCH") if trend == "BEARISH" else "BOS"
            trend = "BULLISH"

            leg_slice = df.iloc[ext_bull_target["idx"] : i + 1]
            low_idx = int(leg_slice["low"].idxmin())
            protected_low = {
                "idx": low_idx,
                "confirm_idx": i,
                "price": float(df["low"].iloc[low_idx]),
                "time": str(df["datetime"].iloc[low_idx]),
            }
            protected_high = None
            weak_high = None
            weak_low = None

            ev = {
                "type": ev_type,
                "scope": "EXTERNAL",
                "direction": "BUY",
                "bar_idx": i,
                "origin_idx": ext_bull_target["idx"],
                "time": str(df["datetime"].iloc[i]),
                "broken_level": round(ext_bull_target["price"], 2),
                "close_price": round(close, 2),
                "displacement": displaced,
            }
            events.append(ev)
            internal_events.append(ev)

        # 2. External Bearish Break (True BOS or CHoCH/MSS)
        elif close < ext_bear_target["price"] and ext_bear_target["idx"] not in broken_ext_lows:
            broken_ext_lows.add(ext_bear_target["idx"])
            broken_int_lows.add(ext_bear_target["idx"])
            displaced = is_displacement_candle(df, i, "BEARISH")
            ev_type = ("MSS" if displaced else "CHoCH") if trend == "BULLISH" else "BOS"
            trend = "BEARISH"

            leg_slice = df.iloc[ext_bear_target["idx"] : i + 1]
            high_idx = int(leg_slice["high"].idxmax())
            protected_high = {
                "idx": high_idx,
                "confirm_idx": i,
                "price": float(df["high"].iloc[high_idx]),
                "time": str(df["datetime"].iloc[high_idx]),
            }
            protected_low = None
            weak_low = None
            weak_high = None

            ev = {
                "type": ev_type,
                "scope": "EXTERNAL",
                "direction": "SELL",
                "bar_idx": i,
                "origin_idx": ext_bear_target["idx"],
                "time": str(df["datetime"].iloc[i]),
                "broken_level": round(ext_bear_target["price"], 2),
                "close_price": round(close, 2),
                "displacement": displaced,
            }
            events.append(ev)
            internal_events.append(ev)

        # 3. Internal Structure Shifts (ending an LTF pullback without rewriting external trend)
        else:
            if close > active_high["price"] and active_high["idx"] not in broken_int_highs:
                broken_int_highs.add(active_high["idx"])
                displaced = is_displacement_candle(df, i, "BULLISH")
                internal_events.append({
                    "type": "iMSS" if displaced else "iCHoCH",
                    "scope": "INTERNAL",
                    "direction": "BUY",
                    "bar_idx": i,
                    "origin_idx": active_high["idx"],
                    "time": str(df["datetime"].iloc[i]),
                    "broken_level": round(active_high["price"], 2),
                    "close_price": round(close, 2),
                    "displacement": displaced,
                })
            elif close < active_low["price"] and active_low["idx"] not in broken_int_lows:
                broken_int_lows.add(active_low["idx"])
                displaced = is_displacement_candle(df, i, "BEARISH")
                internal_events.append({
                    "type": "iMSS" if displaced else "iCHoCH",
                    "scope": "INTERNAL",
                    "direction": "SELL",
                    "bar_idx": i,
                    "origin_idx": active_low["idx"],
                    "time": str(df["datetime"].iloc[i]),
                    "broken_level": round(active_low["price"], 2),
                    "close_price": round(close, 2),
                    "displacement": displaced,
                })

    if trend == "BULLISH" and protected_low is not None:
        range_low = protected_low["price"]
        range_high = float(df["high"].iloc[protected_low["idx"] :].max())
    elif trend == "BEARISH" and protected_high is not None:
        range_high = protected_high["price"]
        range_low = float(df["low"].iloc[protected_high["idx"] :].min())
    else:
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
        "last_high": round(range_high, 2),
        "last_low": round(range_low, 2),
        "protected_swing": protected_low if trend == "BULLISH" else protected_high,
        "dealing_range": {
            "high": round(range_high, 2),
            "low": round(range_low, 2),
            "equilibrium": round(eq, 2),
            "current_zone": pd_zone,
        },
        "latest_event": last_ev,
        "events": events[-6:],
        "internal_events": internal_events[-8:],
        "highs": highs,
        "lows": lows,
        "reason": reason,
    }


def detect_liquidity_pools(df: pd.DataFrame, highs: list, lows: list) -> dict:
    """Maps DST-proof Asian Range (19:00-02:00 NY), True-Day PDH/PDL (17:00 NY rollover), and intact EQH/EQL."""
    atr = float(df["atr"].iloc[-1]) or 1.5
    tol = atr * EQ_LEVEL_ATR_TOL

    eqh, eql = [], []
    recent_h = highs[-15:]
    for i in range(len(recent_h)):
        for j in range(i + 1, len(recent_h)):
            idx_a, idx_b = recent_h[i]["idx"], recent_h[j]["idx"]
            if idx_b - idx_a >= 4:
                pa, pb = recent_h[i]["price"], recent_h[j]["price"]
                if abs(pb - pa) <= tol:
                    between_max = float(df["high"].iloc[idx_a + 1 : idx_b].max())
                    if between_max <= max(pa, pb) + tol:
                        eqh.append(round((pa + pb) / 2.0, 2))

    recent_l = lows[-15:]
    for i in range(len(recent_l)):
        for j in range(i + 1, len(recent_l)):
            idx_a, idx_b = recent_l[i]["idx"], recent_l[j]["idx"]
            if idx_b - idx_a >= 4:
                pa, pb = recent_l[i]["price"], recent_l[j]["price"]
                if abs(pb - pa) <= tol:
                    between_min = float(df["low"].iloc[idx_a + 1 : idx_b].min())
                    if between_min >= min(pa, pb) - tol:
                        eql.append(round((pa + pb) / 2.0, 2))

    dt_series = df["datetime"].dt.tz_convert(NY_TZ) if NY_TZ is not None else df["datetime"]
    latest_dt = dt_series.iloc[-1]

    if NY_TZ is not None:
        if latest_dt.hour >= 19:
            asian_start = latest_dt.normalize() + pd.Timedelta(hours=19)
            asian_end = asian_start + pd.Timedelta(hours=7)
        else:
            asian_end = latest_dt.normalize() + pd.Timedelta(hours=2)
            asian_start = asian_end - pd.Timedelta(hours=7)
        asian_df = df[(dt_series >= asian_start) & (dt_series < asian_end)]
        asian_complete = bool(latest_dt >= asian_end)
    else:
        latest_date = latest_dt.date()
        asian_df = df[(dt_series.dt.date == latest_date) & (dt_series.dt.hour >= 0) & (dt_series.dt.hour < 7)]
        asian_complete = bool(latest_dt.hour >= 7)

    asian_high = round(float(asian_df["high"].max()), 2) if (asian_complete and not asian_df.empty) else None
    asian_low = round(float(asian_df["low"].min()), 2) if (asian_complete and not asian_df.empty) else None

    if NY_TZ is not None:
        trading_days = (dt_series + pd.Timedelta(hours=7)).dt.date
    else:
        trading_days = dt_series.dt.date

    unique_days = sorted(trading_days.unique())
    pdh, pdl = None, None
    if len(unique_days) >= 2:
        prev_df = df[trading_days == unique_days[-2]]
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


def detect_liquidity_sweep(df: pd.DataFrame, direction: str, pools: dict, highs: list, lows: list, lookback_bars: int = 18):
    """
    Textbook ICT Liquidity Sweep vs. Liquidity Run (Breakdown):
      1. Approaches from the intact side (bar i opens on intact side of the pool)
      2. Pierces by >= MIN_SWEEP_ATR_MULT * ATR (filters 1-cent feed noise)
      3. Reclaims on bar i (1-Bar Wick Sweep) OR bar i+1 (2-Bar Turtle Soup)
      4. Never invalidated afterward by a body close back past the level or sweep extreme
    """
    start_idx = max(0, len(df) - lookback_bars)
    latest_close = float(df["close"].iloc[-1])

    def _is_after_asian(ts: pd.Timestamp) -> bool:
        if NY_TZ is not None:
            h = ts.tz_convert(NY_TZ).hour
            return 2 <= h < 19
        return ts.hour >= 7

    if direction == "BUY":
        candidates: list[tuple[str, float, int]] = []
        if pools["asian_low"] is not None:
            candidates.append(("Asian Low (SSL)", pools["asian_low"], -1))
        if pools["pdl"] is not None:
            candidates.append(("Previous Day Low (PDL)", pools["pdl"], -1))
        for lvl in pools["eql"]:
            candidates.append(("Equal Lows (EQL)", lvl, -1))
        for sw in lows[-8:]:
            candidates.append(("Swing Low (SSL)", sw["price"], sw["confirm_idx"]))

        for i in range(len(df) - 1, start_idx - 1, -1):
            c_open = float(df["open"].iloc[i])
            c_low = float(df["low"].iloc[i])
            c_close = float(df["close"].iloc[i])
            c_ts = df["datetime"].iloc[i]
            c_atr = float(df["atr"].iloc[i]) or 1.5
            min_pierce = c_atr * MIN_SWEEP_ATR_MULT
            after_closes = df["close"].iloc[i + 1 :]

            for label, lvl, min_idx in candidates:
                if min_idx >= 0 and i <= min_idx:
                    continue
                if "Asian" in label and not _is_after_asian(c_ts):
                    continue
                if c_open < lvl or (lvl - c_low) < min_pierce or latest_close <= lvl:
                    continue

                one_bar_sweep = c_close > lvl
                two_bar_sweep = (c_close <= lvl) and (not after_closes.empty) and (float(after_closes.iloc[0]) > lvl)
                if not (one_bar_sweep or two_bar_sweep):
                    continue

                post_reclaim = df.iloc[i + 1 :] if one_bar_sweep else df.iloc[i + 2 :]
                if not post_reclaim.empty and (bool((post_reclaim["close"] < lvl).any()) or bool((post_reclaim["close"] < c_low).any())):
                    continue

                ext_slice = df["low"].iloc[i:]
                extreme_idx = int(ext_slice.idxmin())
                swept_ext = float(ext_slice.loc[extreme_idx])
                return {
                    "pool": label,
                    "level": round(lvl, 2),
                    "swept_extreme": round(swept_ext, 2),
                    "sweep_idx": i,
                    "extreme_idx": extreme_idx,
                    "sweep_type": "1-Bar Wick" if one_bar_sweep else "2-Bar Turtle Soup",
                    "time": str(c_ts),
                }
    else:
        candidates = []
        if pools["asian_high"] is not None:
            candidates.append(("Asian High (BSL)", pools["asian_high"], -1))
        if pools["pdh"] is not None:
            candidates.append(("Previous Day High (PDH)", pools["pdh"], -1))
        for lvl in pools["eqh"]:
            candidates.append(("Equal Highs (EQH)", lvl, -1))
        for sw in highs[-8:]:
            candidates.append(("Swing High (BSL)", sw["price"], sw["confirm_idx"]))

        for i in range(len(df) - 1, start_idx - 1, -1):
            c_open = float(df["open"].iloc[i])
            c_high = float(df["high"].iloc[i])
            c_close = float(df["close"].iloc[i])
            c_ts = df["datetime"].iloc[i]
            c_atr = float(df["atr"].iloc[i]) or 1.5
            min_pierce = c_atr * MIN_SWEEP_ATR_MULT
            after_closes = df["close"].iloc[i + 1 :]

            for label, lvl, min_idx in candidates:
                if min_idx >= 0 and i <= min_idx:
                    continue
                if "Asian" in label and not _is_after_asian(c_ts):
                    continue
                if c_open > lvl or (c_high - lvl) < min_pierce or latest_close >= lvl:
                    continue

                one_bar_sweep = c_close < lvl
                two_bar_sweep = (c_close >= lvl) and (not after_closes.empty) and (float(after_closes.iloc[0]) < lvl)
                if not (one_bar_sweep or two_bar_sweep):
                    continue

                post_reclaim = df.iloc[i + 1 :] if one_bar_sweep else df.iloc[i + 2 :]
                if not post_reclaim.empty and (bool((post_reclaim["close"] > lvl).any()) or bool((post_reclaim["close"] > c_high).any())):
                    continue

                ext_slice = df["high"].iloc[i:]
                extreme_idx = int(ext_slice.idxmax())
                swept_ext = float(ext_slice.loc[extreme_idx])
                return {
                    "pool": label,
                    "level": round(lvl, 2),
                    "swept_extreme": round(swept_ext, 2),
                    "sweep_idx": i,
                    "extreme_idx": extreme_idx,
                    "sweep_type": "1-Bar Wick" if one_bar_sweep else "2-Bar Turtle Soup",
                    "time": str(c_ts),
                }
    return None


def detect_cisd(df: pd.DataFrame, direction: str, extreme_idx: int) -> dict | None:
    """
    Updated Textbook ICT CISD:
      1. Anchors to consecutive opposing-close delivery run printing extreme_idx (doji breaks run)
      2. Requires strict candle BODY CLOSE beyond the opening price of the first candle in that run
      3. Freezes swept extreme at confirmation — fails immediately if a later candle trades past it
    """
    idx = extreme_idx
    if direction == "BUY":
        frozen_low = float(df["low"].iloc[extreme_idx])
        while idx > 0 and df["close"].iloc[idx] >= df["open"].iloc[idx] and idx >= extreme_idx - 2:
            idx -= 1
        if df["close"].iloc[idx] >= df["open"].iloc[idx]:
            return None
        first_idx = idx
        while first_idx > 0 and df["close"].iloc[first_idx - 1] < df["open"].iloc[first_idx - 1]:
            first_idx -= 1
        cisd_level = float(df["open"].iloc[first_idx])
        run_len = idx - first_idx + 1

        for j in range(extreme_idx, len(df)):
            if float(df["close"].iloc[j]) > cisd_level:
                post = df.iloc[j + 1 :]
                if not post.empty and bool((post["low"] < frozen_low).any()):
                    return None
                return {
                    "confirmed": True,
                    "bar_idx": j,
                    "origin_idx": first_idx,
                    "level": round(cisd_level, 2),
                    "run_candles": run_len,
                    "displaced": is_displacement_candle(df, j, "BULLISH"),
                    "time": str(df["datetime"].iloc[j]),
                }
    else:
        frozen_high = float(df["high"].iloc[extreme_idx])
        while idx > 0 and df["close"].iloc[idx] <= df["open"].iloc[idx] and idx >= extreme_idx - 2:
            idx -= 1
        if df["close"].iloc[idx] <= df["open"].iloc[idx]:
            return None
        first_idx = idx
        while first_idx > 0 and df["close"].iloc[first_idx - 1] > df["open"].iloc[first_idx - 1]:
            first_idx -= 1
        cisd_level = float(df["open"].iloc[first_idx])
        run_len = idx - first_idx + 1

        for j in range(extreme_idx, len(df)):
            if float(df["close"].iloc[j]) < cisd_level:
                post = df.iloc[j + 1 :]
                if not post.empty and bool((post["high"] > frozen_high).any()):
                    return None
                return {
                    "confirmed": True,
                    "bar_idx": j,
                    "origin_idx": first_idx,
                    "level": round(cisd_level, 2),
                    "run_candles": run_len,
                    "displaced": is_displacement_candle(df, j, "BEARISH"),
                    "time": str(df["datetime"].iloc[j]),
                }
    return None


def find_unmitigated_fvg_and_ifvg(df: pd.DataFrame, direction: str, min_bar_idx: int = 2, max_bars_back: int = 30):
    """Finds the most recent fresh, unmitigated directional FVG and valid iFVG (with directional C2 check)."""
    start = max(2, min_bar_idx, len(df) - max_bars_back)
    fvg, ifvg = None, None

    for i in range(len(df) - 1, start - 1, -1):
        c1, c2, c3 = df.iloc[i - 2], df.iloc[i - 1], df.iloc[i]
        after = df.iloc[i + 1 :]
        atr = float(df["atr"].iloc[i]) or 1.0
        min_gap = atr * MIN_FVG_ATR_MULT

        if fvg is None:
            if direction == "BUY" and c2["close"] > c2["open"] and (float(c3["low"]) - float(c1["high"])) >= min_gap:
                low_b, high_b = float(c1["high"]), float(c3["low"])
                ce = (low_b + high_b) / 2.0
                invalidated = (not after.empty) and bool((after["close"] < low_b).any())
                mitigated = (not after.empty) and bool((after["low"] <= ce).any())
                if not invalidated and not mitigated:
                    fvg = {
                        "type": "Bullish FVG",
                        "bar_idx": i,
                        "low": round(low_b, 2),
                        "high": round(high_b, 2),
                        "ce": round(ce, 2),
                        "time": str(c3["datetime"]),
                    }
            elif direction == "SELL" and c2["close"] < c2["open"] and (float(c1["low"]) - float(c3["high"])) >= min_gap:
                low_b, high_b = float(c3["high"]), float(c1["low"])
                ce = (low_b + high_b) / 2.0
                invalidated = (not after.empty) and bool((after["close"] > high_b).any())
                mitigated = (not after.empty) and bool((after["high"] >= ce).any())
                if not invalidated and not mitigated:
                    fvg = {
                        "type": "Bearish FVG",
                        "bar_idx": i,
                        "low": round(low_b, 2),
                        "high": round(high_b, 2),
                        "ce": round(ce, 2),
                        "time": str(c3["datetime"]),
                    }

        if ifvg is None and not after.empty:
            if direction == "BUY" and c2["close"] < c2["open"] and (float(c1["low"]) - float(c3["high"])) >= min_gap:
                low_b, high_b = float(c3["high"]), float(c1["low"])
                ce = (low_b + high_b) / 2.0
                inv_bars = after.index[after["close"] > high_b]
                if len(inv_bars) > 0:
                    inv_idx = int(inv_bars[0])
                    if inv_idx >= min_bar_idx and (inv_idx - i) <= 20:
                        post_inv = df.iloc[inv_idx + 1 :]
                        re_invalidated = (not post_inv.empty) and bool((post_inv["close"] < low_b).any())
                        mitigated = (not post_inv.empty) and bool((post_inv["low"] <= ce).any())
                        if not re_invalidated and not mitigated:
                            ifvg = {
                                "type": "Bullish iFVG",
                                "bar_idx": inv_idx,
                                "low": round(low_b, 2),
                                "high": round(high_b, 2),
                                "ce": round(ce, 2),
                                "time": str(df["datetime"].iloc[inv_idx]),
                            }
            elif direction == "SELL" and c2["close"] > c2["open"] and (float(c3["low"]) - float(c1["high"])) >= min_gap:
                low_b, high_b = float(c1["high"]), float(c3["low"])
                ce = (low_b + high_b) / 2.0
                inv_bars = after.index[after["close"] < low_b]
                if len(inv_bars) > 0:
                    inv_idx = int(inv_bars[0])
                    if inv_idx >= min_bar_idx and (inv_idx - i) <= 20:
                        post_inv = df.iloc[inv_idx + 1 :]
                        re_invalidated = (not post_inv.empty) and bool((post_inv["close"] > high_b).any())
                        mitigated = (not post_inv.empty) and bool((post_inv["high"] >= ce).any())
                        if not re_invalidated and not mitigated:
                            ifvg = {
                                "type": "Bearish iFVG",
                                "bar_idx": inv_idx,
                                "low": round(low_b, 2),
                                "high": round(high_b, 2),
                                "ce": round(ce, 2),
                                "time": str(df["datetime"].iloc[inv_idx]),
                            }

        if fvg and ifvg:
            break
    return fvg, ifvg


def find_order_block(df: pd.DataFrame, direction: str, break_idx: int, lookback: int = 15):
    """
    Updated Textbook ICT Order Block:
      1. Captures consecutive opposing-close candle series right before the impulse leg (up to 3 candles)
      2. Filters out extreme news-spike candles (>= 2.5 * ATR)
      3. Uses true ICT Body Mean Threshold = 50% of OB body (immune to Gold wick distortion)
      4. Checks mitigation & invalidation across all bars after the OB series and confirms FVG/imbalance
    """
    start = max(0, break_idx - lookback)
    for i in range(break_idx - 1, start - 1, -1):
        c = df.iloc[i]
        is_opp = (c["close"] < c["open"]) if direction == "BUY" else (c["close"] > c["open"])
        if not is_opp:
            continue

        first_i = i
        while first_i > start and (i - first_i) < 2:
            prev_c = df.iloc[first_i - 1]
            prev_opp = (prev_c["close"] < prev_c["open"]) if direction == "BUY" else (prev_c["close"] > prev_c["open"])
            if prev_opp:
                first_i -= 1
            else:
                break

        ob_slice = df.iloc[first_i : i + 1]
        atr = float(df["atr"].iloc[i]) or 1.5
        ob_low = float(ob_slice["low"].min())
        ob_high = float(ob_slice["high"].max())

        if (ob_high - ob_low) >= (atr * OB_MAX_SPIKE_ATR_MULT):
            continue

        if direction == "BUY":
            ob_open = float(df["open"].iloc[first_i])
            body_bottom = float(ob_slice["close"].min())
            body_top = max(ob_open, float(ob_slice["open"].max()))
            mt = (body_top + body_bottom) / 2.0
            after_ob = df.iloc[i + 2 :]
            invalidated = (not after_ob.empty) and bool((after_ob["close"] < ob_low).any())
            mitigated = (not after_ob.empty) and bool((after_ob["low"] <= mt).any())
            has_imbalance = any(has_local_fvg(df, k, "BULLISH") for k in range(i + 1, min(len(df), break_idx + 2)))
            if not invalidated and not mitigated:
                return {
                    "type": "Bullish OB",
                    "bar_idx": first_i,
                    "candles_in_series": i - first_i + 1,
                    "open": round(ob_open, 2),
                    "low": round(ob_low, 2),
                    "high": round(ob_high, 2),
                    "mean_threshold": round(mt, 2),
                    "has_imbalance": has_imbalance,
                    "time": str(df["datetime"].iloc[first_i]),
                }
        else:
            ob_open = float(df["open"].iloc[first_i])
            body_top = float(ob_slice["close"].max())
            body_bottom = min(ob_open, float(ob_slice["open"].min()))
            mt = (body_top + body_bottom) / 2.0
            after_ob = df.iloc[i + 2 :]
            invalidated = (not after_ob.empty) and bool((after_ob["close"] > ob_high).any())
            mitigated = (not after_ob.empty) and bool((after_ob["high"] >= mt).any())
            has_imbalance = any(has_local_fvg(df, k, "BEARISH") for k in range(i + 1, min(len(df), break_idx + 2)))
            if not invalidated and not mitigated:
                return {
                    "type": "Bearish OB",
                    "bar_idx": first_i,
                    "candles_in_series": i - first_i + 1,
                    "open": round(ob_open, 2),
                    "low": round(ob_low, 2),
                    "high": round(ob_high, 2),
                    "mean_threshold": round(mt, 2),
                    "has_imbalance": has_imbalance,
                    "time": str(df["datetime"].iloc[first_i]),
                }
        break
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


def build_trade_plan(
    direction: str,
    entry: float,
    sl_anchor: float,
    atr: float,
    last_close: float,
    h4_struct: dict,
) -> tuple[dict | None, str | None]:
    """Builds a real-cash validated limit-order plan with SL ATR guardrails and lot-cap safety."""
    min_sl = max(MIN_SL_POINTS, atr * MIN_SL_ATR_MULT)
    max_sl = atr * MAX_SL_ATR_MULT

    if direction == "BUY":
        sl = round(sl_anchor - atr * ATR_SL_BUFFER, 2)
        risk = round(entry - sl, 2)
        if risk <= 0:
            return None, "Invalid SL geometry (SL >= Entry)."
        if risk < min_sl or risk > max_sl:
            return None, f"SL ({risk:.2f} pts) outside safe ATR bounds ({min_sl:.2f}-{max_sl:.2f})."
        tp1 = round(entry + risk * MIN_RR_TP1, 2)
        tp2 = round(max(h4_struct["last_high"], entry + risk * 3.0), 2)
        if last_close < entry:
            return None, f"Price ({last_close:.2f}) already below BUY LIMIT entry ({entry:.2f})."
        if last_close >= tp1:
            return None, f"Price ({last_close:.2f}) already reached TP1 ({tp1:.2f})."
        order_type = "BUY LIMIT"
    else:
        sl = round(sl_anchor + atr * ATR_SL_BUFFER, 2)
        risk = round(sl - entry, 2)
        if risk <= 0:
            return None, "Invalid SL geometry (SL <= Entry)."
        if risk < min_sl or risk > max_sl:
            return None, f"SL ({risk:.2f} pts) outside safe ATR bounds ({min_sl:.2f}-{max_sl:.2f})."
        tp1 = round(entry - risk * MIN_RR_TP1, 2)
        tp2 = round(min(h4_struct["last_low"], entry - risk * 3.0), 2)
        if last_close > entry:
            return None, f"Price ({last_close:.2f}) already above SELL LIMIT entry ({entry:.2f})."
        if last_close <= tp1:
            return None, f"Price ({last_close:.2f}) already reached TP1 ({tp1:.2f})."
        order_type = "SELL LIMIT"

    sizing = calculate_position_size(entry, sl)
    if REJECT_IF_BELOW_MIN_LOT and sizing["recommended_lot_size"] < MIN_LOT_SIZE:
        max_usd = round(ACCOUNT_BALANCE * (RISK_PER_TRADE_PCT / 100.0), 2)
        return None, f"Setup skipped: SL ({risk:.2f} pts) exceeds 0.01-lot risk cap (${max_usd})."

    return {
        "order_type": order_type,
        "entry": round(entry, 2),
        "stop_loss": sl,
        "tp1": tp1,
        "tp2": tp2,
        "risk_points": risk,
        "rr_tp1": MIN_RR_TP1,
        "position_sizing": sizing,
    }, None


def detect_bro_1h_levels(h1_raw: pd.DataFrame) -> dict:
    """
    BRO Strategy 1H Level Marker (mirrored from Pine Script Strategy 1):
      - PDH / PDL (NY 17:00 rollover)
      - Swing High (BSL) / Swing Low (SSL) via pivot length BRO_LIQ_SWING_LEN (20)
      - Swing Order Blocks (OB+ / OB-) via leg structure BRO_SWING_OB_LEN (50) + ATR(200) volatility guard
      - Swing Fair Value Gaps (FVG+ / FVG-) via ATR(14) * 0.5 min gap, Close-mitigated
    """
    df = prepare_df(h1_raw)
    n = len(df)
    if n < 10:
        return {"pdh": None, "pdl": None, "bsl": [], "ssl": [], "swing_obs": [], "bull_fvgs": [], "bear_fvgs": []}

    # 1. PDH / PDL
    dt_series = df["datetime"].dt.tz_convert(NY_TZ) if NY_TZ is not None else df["datetime"]
    trading_days = (dt_series + pd.Timedelta(hours=7)).dt.date if NY_TZ is not None else dt_series.dt.date
    unique_days = sorted(trading_days.unique())
    pdh, pdl = None, None
    if len(unique_days) >= 2:
        prev_df = df[trading_days == unique_days[-2]]
        if not prev_df.empty:
            pdh = round(float(prev_df["high"].max()), 2)
            pdl = round(float(prev_df["low"].min()), 2)

    # Volatility-filtered parsed highs/lows (exact Pine ATR 200 filter)
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev_close).abs(), (df["low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr200 = tr.ewm(alpha=1.0 / 200.0, adjust=False).mean()
    high_vol = (df["high"] - df["low"]) >= (2.0 * atr200)
    parsed_highs = df["low"].where(high_vol, df["high"]).tolist()
    parsed_lows = df["high"].where(high_vol, df["low"]).tolist()
    highs_l = df["high"].tolist()
    lows_l = df["low"].tolist()
    closes_l = df["close"].tolist()
    opens_l = df["open"].tolist()
    atrs14 = df["atr"].tolist()
    times_l = [str(t) for t in df["datetime"]]

    # 2. Swing Order Blocks (exact Pine leg() structure)
    ob_len = BRO_SWING_OB_LEN
    cur_leg = 0
    prev_leg = 0
    sw_high = {"level": None, "crossed": False, "idx": 0}
    sw_low = {"level": None, "crossed": False, "idx": 0}
    swing_obs: list[dict] = []

    if n > ob_len + 1:
        for i in range(ob_len, n):
            prev_leg = cur_leg
            win_h = max(highs_l[i - ob_len + 1 : i + 1])
            win_l = min(lows_l[i - ob_len + 1 : i + 1])
            if highs_l[i - ob_len] > win_h:
                cur_leg = 0  # BEARISH_LEG
            elif lows_l[i - ob_len] < win_l:
                cur_leg = 1  # BULLISH_LEG

            leg_chg = cur_leg - prev_leg
            if leg_chg == 1:
                sw_low = {"level": lows_l[i - ob_len], "crossed": False, "idx": i - ob_len}
            elif leg_chg == -1:
                sw_high = {"level": highs_l[i - ob_len], "crossed": False, "idx": i - ob_len}

            c = closes_l[i]
            prev_c = closes_l[i - 1]
            h = highs_l[i]
            l = lows_l[i]

            if sw_high["level"] is not None and not sw_high["crossed"] and prev_c <= sw_high["level"] and c > sw_high["level"]:
                sw_high["crossed"] = True
                start_i = max(0, sw_high["idx"])
                if i > start_i:
                    sl_arr = parsed_lows[start_i:i]
                    p_idx = start_i + sl_arr.index(min(sl_arr))
                    swing_obs.insert(0, {
                        "type": "OB+",
                        "bias": "BULLISH",
                        "bar_high": round(float(parsed_highs[p_idx]), 2),
                        "bar_low": round(float(parsed_lows[p_idx]), 2),
                        "time": times_l[p_idx],
                    })
                    if len(swing_obs) > 100:
                        swing_obs.pop()

            if sw_low["level"] is not None and not sw_low["crossed"] and prev_c >= sw_low["level"] and c < sw_low["level"]:
                sw_low["crossed"] = True
                start_i = max(0, sw_low["idx"])
                if i > start_i:
                    sl_arr = parsed_highs[start_i:i]
                    p_idx = start_i + sl_arr.index(max(sl_arr))
                    swing_obs.insert(0, {
                        "type": "OB-",
                        "bias": "BEARISH",
                        "bar_high": round(float(parsed_highs[p_idx]), 2),
                        "bar_low": round(float(parsed_lows[p_idx]), 2),
                        "time": times_l[p_idx],
                    })
                    if len(swing_obs) > 100:
                        swing_obs.pop()

            # High/Low mitigation (matches Pine default obMitigationInput = 'High/Low')
            swing_obs = [
                ob for ob in swing_obs
                if not ((ob["bias"] == "BEARISH" and h > ob["bar_high"]) or (ob["bias"] == "BULLISH" and l < ob["bar_low"]))
            ]

    # 3. Swing Fair Value Gaps (Close mitigation, ATR14 * 0.5)
    bull_fvgs: list[dict] = []
    bear_fvgs: list[dict] = []
    for i in range(2, n):
        min_gap = (atrs14[i] or 1.0) * BRO_FVG_MIN_ATR_MULT
        if lows_l[i] > highs_l[i - 2] and closes_l[i - 1] > opens_l[i - 1] and (lows_l[i] - highs_l[i - 2]) >= min_gap:
            bull_fvgs.insert(0, {
                "type": "FVG+",
                "bias": "BULLISH",
                "top": round(float(lows_l[i]), 2),
                "btm": round(float(highs_l[i - 2]), 2),
                "time": times_l[i - 1],
            })
            if len(bull_fvgs) > 50:
                bull_fvgs.pop()
        if highs_l[i] < lows_l[i - 2] and closes_l[i - 1] < opens_l[i - 1] and (lows_l[i - 2] - highs_l[i]) >= min_gap:
            bear_fvgs.insert(0, {
                "type": "FVG-",
                "bias": "BEARISH",
                "top": round(float(lows_l[i - 2]), 2),
                "btm": round(float(highs_l[i]), 2),
                "time": times_l[i - 1],
            })
            if len(bear_fvgs) > 50:
                bear_fvgs.pop()

        c = closes_l[i]
        bull_fvgs = [z for z in bull_fvgs if not (c < z["btm"])]
        bear_fvgs = [z for z in bear_fvgs if not (c > z["top"])]

    # 4. Swing Liquidity Highs (BSL) / Lows (SSL) via pivot length BRO_LIQ_SWING_LEN
    liq_len = BRO_LIQ_SWING_LEN
    bsl_levels: list[dict] = []
    ssl_levels: list[dict] = []
    if n > (2 * liq_len + 1):
        for i in range(liq_len, n - liq_len):
            piv_h = highs_l[i]
            if piv_h >= max(highs_l[i - liq_len : i + liq_len + 1]):
                after_closes = closes_l[i + liq_len + 1 :]
                if not any(cc > piv_h for cc in after_closes):
                    bsl_levels.insert(0, {"price": round(float(piv_h), 2), "time": times_l[i], "bias": "BEARISH"})
            piv_l = lows_l[i]
            if piv_l <= min(lows_l[i - liq_len : i + liq_len + 1]):
                after_closes = closes_l[i + liq_len + 1 :]
                if not any(cc < piv_l for cc in after_closes):
                    ssl_levels.insert(0, {"price": round(float(piv_l), 2), "time": times_l[i], "bias": "BULLISH"})

    return {
        "pdh": pdh,
        "pdl": pdl,
        "bsl": bsl_levels[:BRO_MAX_LIQ_LEVELS],
        "ssl": ssl_levels[:BRO_MAX_LIQ_LEVELS],
        "swing_obs": swing_obs[:BRO_MAX_SWING_OBS],
        "bull_fvgs": bull_fvgs[:BRO_MAX_SWING_FVGS],
        "bear_fvgs": bear_fvgs[:BRO_MAX_SWING_FVGS],
    }


def evaluate_bro_strategy(h1_raw: pd.DataFrame, ltf_raw: pd.DataFrame) -> dict:
    """
    Evaluates BRO Strategy: marks 1H levels (PDH/PDL, Swing BSL/SSL, Swing OB, Swing FVG)
    and checks the latest closed 15M candle for body Close Cross or Wick Sweep.
    """
    levels = detect_bro_1h_levels(h1_raw)
    ltf = prepare_df(ltf_raw)
    if len(ltf) < 2:
        return {
            "strategy_name": "BRO Strategy",
            "triggered": False,
            "bias": "● NEUTRAL",
            "killzone": None,
            "in_killzone": False,
            "price": None,
            "candle_time_utc": "",
            "events": [],
            "levels_1h": levels,
        }

    bar = ltf.iloc[-1]
    prev_close = float(ltf["close"].iloc[-2])
    o, h, l, c = float(bar["open"]), float(bar["high"]), float(bar["low"]), float(bar["close"])
    ts = str(bar["datetime"])
    killzone = get_active_killzone(bar["datetime"])

    events: list[dict] = []
    has_bull = False
    has_bear = False

    def _emit(label: str, ev_type: str, price_val: float, direction: str) -> None:
        nonlocal has_bull, has_bear
        events.append({
            "label": label,
            "type": ev_type,
            "price": round(float(price_val), 2),
            "direction": direction,
        })
        if direction == "BULLISH":
            has_bull = True
        else:
            has_bear = True

    # 1. PDH / PDL
    pdh, pdl = levels["pdh"], levels["pdl"]
    if pdh is not None:
        if c > pdh and prev_close <= pdh:
            _emit("PDH Cross ▲", "CLOSE", pdh, "BULLISH")
        elif h > pdh and c <= pdh:
            _emit("PDH Sweep ▼", "SWEEP", pdh, "BEARISH")
    if pdl is not None:
        if c < pdl and prev_close >= pdl:
            _emit("PDL Cross ▼", "CLOSE", pdl, "BEARISH")
        elif l < pdl and c >= pdl:
            _emit("PDL Sweep ▲", "SWEEP", pdl, "BULLISH")

    # 2. 1H Swing High (BSL) / Swing Low (SSL)
    for lv in levels["bsl"]:
        px = lv["price"]
        if c > px and prev_close <= px:
            _emit("BSL Cross ▲", "CLOSE", px, "BULLISH")
        elif h > px and c <= px:
            _emit("BSL Sweep ▼", "SWEEP", px, "BEARISH")

    for lv in levels["ssl"]:
        px = lv["price"]
        if c < px and prev_close >= px:
            _emit("SSL Cross ▼", "CLOSE", px, "BEARISH")
        elif l < px and c >= px:
            _emit("SSL Sweep ▲", "SWEEP", px, "BULLISH")

    # 3. 1H Swing Order Blocks
    for ob in levels["swing_obs"]:
        ob_h, ob_l = ob["bar_high"], ob["bar_low"]
        if ob["bias"] == "BEARISH":
            if c > ob_h and prev_close <= ob_h:
                _emit("Swing OB Cross ▲", "CLOSE", ob_h, "BULLISH")
            elif h > ob_l and c <= ob_h:
                _emit("Swing OB Sweep ▼", "SWEEP", ob_l, "BEARISH")
        else:
            if c < ob_l and prev_close >= ob_l:
                _emit("Swing OB Cross ▼", "CLOSE", ob_l, "BEARISH")
            elif l < ob_h and c >= ob_l:
                _emit("Swing OB Sweep ▲", "SWEEP", ob_h, "BULLISH")

    # 4. 1H Swing Fair Value Gaps
    for z in levels["bull_fvgs"]:
        if c < z["btm"] and prev_close >= z["btm"]:
            _emit("Swing FVG Cross ▼", "CLOSE", z["btm"], "BEARISH")
        elif l < z["top"] and c >= z["btm"]:
            _emit("Swing FVG Sweep ▲", "SWEEP", z["top"], "BULLISH")

    for z in levels["bear_fvgs"]:
        if c > z["top"] and prev_close <= z["top"]:
            _emit("Swing FVG Cross ▲", "CLOSE", z["top"], "BULLISH")
        elif h > z["btm"] and c <= z["top"]:
            _emit("Swing FVG Sweep ▼", "SWEEP", z["btm"], "BEARISH")

    if has_bull and not has_bear:
        bias_txt = "▲ BULLISH"
    elif has_bear and not has_bull:
        bias_txt = "▼ BEARISH"
    elif has_bull and has_bear:
        bias_txt = "● MIXED"
    else:
        bias_txt = "● NEUTRAL"

    return {
        "strategy_name": "BRO Strategy",
        "triggered": bool(events),
        "bias": bias_txt,
        "killzone": killzone,
        "in_killzone": bool(killzone),
        "price": round(c, 2),
        "candle_time_utc": ts,
        "open": round(o, 2),
        "high": round(h, 2),
        "low": round(l, 2),
        "close": round(c, 2),
        "events": events,
        "levels_1h": levels,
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
    last_close = float(ltf["close"].iloc[-1])
    killzone = get_active_killzone(latest_ts)

    result = {
        "setup_valid": False,
        "symbol": "XAU/USD",
        "entry_tf": ENTRY_TF,
        "candles_analyzed": {"4h": len(h4), "1h": len(h1), ENTRY_TF: len(ltf)},
        "candle_time_utc": str(latest_ts),
        "killzone": killzone or "Outside Killzone",
    }

    if ENABLE_STRAT_BRO:
        result["bro_strategy"] = evaluate_bro_strategy(h1, ltf)

    if not killzone and not ignore_killzone:
        result["note"] = "Not inside London (02-05 NY) or New York (07-10 NY) Killzone."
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

    h1_eq = h1_s["dealing_range"]["equilibrium"]
    pd_zone = h1_s["dealing_range"]["current_zone"]
    in_valid_pd = (direction == "BUY" and pd_zone == "DISCOUNT") or (direction == "SELL" and pd_zone == "PREMIUM")

    def _entry_in_valid_pd(entry_px: float) -> bool:
        return (entry_px <= h1_eq) if direction == "BUY" else (entry_px >= h1_eq)

    pools = detect_liquidity_pools(ltf, ltf_s["highs"], ltf_s["lows"])
    sweep = detect_liquidity_sweep(ltf, direction, pools, ltf_s["highs"], ltf_s["lows"], lookback_bars=18)

    # Fresh LTF break (accepts both External BOS/MSS and Internal iMSS ending an HTF pullback)
    recent_break = None
    for ev in reversed(ltf_s["internal_events"]):
        if ev["direction"] == direction and (len(ltf) - 1 - ev["bar_idx"]) <= 12:
            recent_break = ev
            break

    post_sweep_break = (
        recent_break if (sweep and recent_break and recent_break["bar_idx"] >= sweep["sweep_idx"]) else None
    )

    fvg, ifvg = find_unmitigated_fvg_and_ifvg(ltf, direction, min_bar_idx=2, max_bars_back=30)
    post_sweep_fvg, post_sweep_ifvg = (
        find_unmitigated_fvg_and_ifvg(ltf, direction, min_bar_idx=sweep["sweep_idx"], max_bars_back=30)
        if sweep
        else (None, None)
    )

    cisd = detect_cisd(ltf, direction, sweep["extreme_idx"]) if sweep else None
    ob = find_order_block(ltf, direction, recent_break["bar_idx"]) if recent_break else None
    atr = float(ltf["atr"].iloc[-1]) or 1.5
    ote = calc_ote_zone(direction, ltf_s["dealing_range"]["low"], ltf_s["dealing_range"]["high"])

    triggered = []
    rejection_notes = []

    # Strategy 1: Sweep -> Post-Sweep MSS/BOS/iMSS (or Displaced CISD) -> Fresh Post-Sweep FVG/iFVG
    if ENABLE_STRAT_SWEEP_MSS_FVG and sweep and (post_sweep_break or (cisd and cisd["displaced"])) and (post_sweep_fvg or post_sweep_ifvg):
        pd_array = post_sweep_fvg or post_sweep_ifvg
        if _entry_in_valid_pd(pd_array["ce"]):
            plan, err = build_trade_plan(direction, pd_array["ce"], sweep["swept_extreme"], atr, last_close, h4_s)
            if plan:
                triggered.append(("ICT Sweep + MSS/CISD + FVG", pd_array, plan))
            elif err:
                rejection_notes.append(err)

    # Strategy 2: Displacement Break + Fresh Imbalanced Order Block Mitigation
    if ENABLE_STRAT_OB_MITIGATION and recent_break and recent_break["displacement"] and ob and ob["has_imbalance"]:
        if _entry_in_valid_pd(ob["mean_threshold"]):
            sl_anchor = ob["low"] if direction == "BUY" else ob["high"]
            plan, err = build_trade_plan(direction, ob["mean_threshold"], sl_anchor, atr, last_close, h4_s)
            if plan:
                triggered.append(("SMC Displacement + Order Block", ob, plan))
            elif err:
                rejection_notes.append(err)

    # Strategy 3: Asian Range Judas Sweep -> CISD/MSS -> Post-Sweep FVG/iFVG or OB
    if ENABLE_STRAT_ASIAN_JUDAS and sweep and "Asian" in sweep["pool"] and (cisd or post_sweep_break):
        causal_ob = ob if (ob and ob["bar_idx"] >= sweep["sweep_idx"] - 2) else None
        anchor_zone = post_sweep_fvg or post_sweep_ifvg or causal_ob
        if anchor_zone:
            entry_px = anchor_zone.get("ce") or anchor_zone.get("mean_threshold")
            plan, err = build_trade_plan(direction, entry_px, sweep["swept_extreme"], atr, last_close, h4_s)
            if plan:
                triggered.append(("ICT Asian Range Judas Sweep", anchor_zone, plan))
            elif err:
                rejection_notes.append(err)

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
        result["note"] = rejection_notes[0] if rejection_notes else "Waiting for full textbook confluence (strict no-shortcut filter)."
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
        "fvg": post_sweep_fvg or fvg,
        "ifvg": post_sweep_ifvg or ifvg,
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
