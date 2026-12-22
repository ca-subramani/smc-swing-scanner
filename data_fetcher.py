import os
import time
import requests
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

TWELVE_DATA_API_KEY = os.getenv("TWELVE_DATA_API_KEY")
BASE_URL = "https://api.twelvedata.com/time_series"


def fetch_closed_candles(symbol: str = "XAU/USD", interval: str = "4h", outputsize: int = 120) -> pd.DataFrame:
    """
    Fetches OHLC candles from Twelve Data, converts to numeric pandas DataFrame
    sorted oldest -> newest, and drops the latest (potentially incomplete) candle.
    Supported swing intervals: '1h', '4h', '1day'
    """
    if not TWELVE_DATA_API_KEY:
        raise ValueError("Missing TWELVE_DATA_API_KEY in .env file.")

    params = {
        "symbol": symbol,
        "interval": interval,
        "outputsize": outputsize,
        "timezone": "UTC",
        "apikey": TWELVE_DATA_API_KEY,
    }

    response = requests.get(BASE_URL, params=params, timeout=15)
    response.raise_for_status()
    data = response.json()

    if data.get("status") == "error" or "values" not in data:
        raise RuntimeError(f"Twelve Data API error ({interval}): {data.get('message', data)}")

    df = pd.DataFrame(data["values"])
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)

    for col in ["open", "high", "low", "close"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_values("datetime").reset_index(drop=True)

    # Drop the very last candle because it may still be forming (live)
    if len(df) > 1:
        df = df.iloc[:-1].reset_index(drop=True)

    return df[["datetime", "open", "high", "low", "close"]]


def fetch_mtf_xauusd() -> dict[str, pd.DataFrame]:
    """Pulls Daily, 4H, and 1H closed candles with brief spacing for free-tier limits."""
    d1 = fetch_closed_candles("XAU/USD", "1day", outputsize=100)
    time.sleep(1)
    h4 = fetch_closed_candles("XAU/USD", "4h", outputsize=150)
    time.sleep(1)
    h1 = fetch_closed_candles("XAU/USD", "1h", outputsize=150)
    return {"1day": d1, "4h": h4, "1h": h1}


if __name__ == "__main__":
    data = fetch_mtf_xauusd()
    for tf, df in data.items():
        print(f"\n=== XAU/USD {tf} (last 3 closed candles) ===")
        print(df.tail(3).to_string(index=False))
