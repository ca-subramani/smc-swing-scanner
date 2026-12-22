from __future__ import annotations
import json
import os
import requests
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


def explain_signal(setup: dict) -> str:
    """சரிபார்க்கப்பட்ட SMC/ICT JSON தரவை தமிழில் தெளிவான Trade Brief-ஆக மாற்றும்."""
    if not GEMINI_API_KEY:
        raise ValueError("Missing GEMINI_API_KEY in .env file.")

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
    )

    system_rule = (
        "நீங்கள் ஒரு துல்லியமான XAU/USD SMC & ICT டிரேடிங் ஆய்வாளர். "
        "கீழே கொடுக்கப்பட்டுள்ள JSON தரவில் உள்ள எண்களை மட்டுமே அப்படியே பயன்படுத்தவும். "
        "எந்த விலையையும் புதிதாகக் கற்பனை செய்யவோ, round செய்யவோ கூடாது. "
        "BOS, CHoCH, Liquidity Sweep, FVG, Entry, Stop Loss, TP1, TP2, Risk:Reward போன்ற "
        "ஆங்கில டிரேடிங் வார்த்தைகளை அப்படியே வைத்து, விளக்கத்தைத் தெளிவாகவும் சுருக்கமாகவும் தமிழில் எழுதவும்.\n"
        "பதில் இந்த வடிவத்தில் மட்டுமே இருக்க வேண்டும்:\n"
        "1. Direction & Setup (XAU/USD | Killzone | Timeframe)\n"
        "2. Exact Entry / Stop Loss / TP1 / TP2 / Risk Points\n"
        "3. ஏன் இந்த Signal வந்தது? (4H/1H Bias, Sweep, BOS/CHoCH, FVG)\n"
        "4. Invalidation (எந்த candle close நடந்தால் இந்த setup ரத்தாகும்)"
    )

    payload = {
        "contents": [
            {
                "parts": [
                    {
                        "text": f"{system_rule}\n\nVerified Setup JSON:\n{json.dumps(setup, indent=2)}"
                    }
                ]
            }
        ]
    }

    resp = requests.post(url, json=payload, timeout=30)
    if resp.status_code != 200:
        raise RuntimeError(f"Gemini API error ({resp.status_code}): {resp.text}")

    data = resp.json()
    try:
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except (KeyError, IndexError) as exc:
        raise RuntimeError(f"Unexpected Gemini response: {data}") from exc
