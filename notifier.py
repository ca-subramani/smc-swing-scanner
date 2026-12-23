from __future__ import annotations
import os
import requests
from dotenv import load_dotenv

load_dotenv()

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")


def send_alert(message: str) -> None:
    """முதலில் Terminal-ல் காட்டும்; Telegram விவரங்கள் .env-ல் இருந்தால் Telegram-க்கும் அனுப்பும்."""
    print("\n================ TRADE SIGNAL BRIEF ================\n")
    print(message)
    print("\n====================================================\n")

    if not (TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID):
        print("(Telegram skip: TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID இன்னும் .env-ல் சேர்க்கப்படவில்லை.)")
        return

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
    "chat_id": TELEGRAM_CHAT_ID,
    "text": message,
    "parse_mode": "HTML",
    "disable_web_page_preview": True,
}

    resp = requests.post(url, json=payload, timeout=15)
    if resp.status_code == 200:
        print("Telegram alert வெற்றிகரமாக அனுப்பப்பட்டது!")
    else:
        print(f"Telegram error ({resp.status_code}): {resp.text}")
        def send_photo(image_path: str, caption: str = "") -> bool:
    """Sends a PNG chart image to Telegram with an optional HTML caption."""
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("Telegram credentials missing.")
        return False

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto"
    # Telegram photo caption limit is 1024 characters
    data = {
        "chat_id": TELEGRAM_CHAT_ID,
        "caption": caption[:1024],
        "parse_mode": "HTML",
    }

    try:
        with open(image_path, "rb") as img:
            resp = requests.post(url, data=data, files={"photo": img}, timeout=20)
        if resp.status_code == 200:
            print("Telegram chart image sent successfully.")
            return True

        print(f"sendPhoto failed ({resp.status_code}): {resp.text} — retrying without HTML...")
        data.pop("parse_mode", None)
        with open(image_path, "rb") as img:
            fb_resp = requests.post(url, data=data, files={"photo": img}, timeout=20)
        return fb_resp.status_code == 200
    except Exception as exc:
        print(f"Telegram sendPhoto error: {exc}")
        return False

