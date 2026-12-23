from __future__ import annotations
import os
import requests
from dotenv import load_dotenv

load_dotenv()

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")


def send_alert(message: str) -> bool:
    """Sends an HTML-formatted message to Telegram, with plain-text fallback."""
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("Telegram credentials missing (TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID).")
        return False

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": message,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }

    try:
        resp = requests.post(url, json=payload, timeout=15)
        if resp.status_code == 200:
            print("Telegram alert sent successfully.")
            return True

        print(f"HTML send failed ({resp.status_code}): {resp.text} — retrying as plain text...")
        fallback_payload = {
            "chat_id": TELEGRAM_CHAT_ID,
            "text": message,
            "disable_web_page_preview": True,
        }
        fb_resp = requests.post(url, json=fallback_payload, timeout=15)
        if fb_resp.status_code == 200:
            print("Telegram plain-text fallback sent successfully.")
            return True
        print(f"Telegram fallback failed ({fb_resp.status_code}): {fb_resp.text}")
        return False
    except Exception as exc:
        print(f"Telegram request error: {exc}")
        return False


def send_photo(image_path: str, caption: str = "") -> bool:
    """Sends a compressed photo preview to Telegram (use send_document for lossless PNG)."""
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("Telegram credentials missing.")
        return False

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto"
    data = {
        "chat_id": TELEGRAM_CHAT_ID,
        "caption": caption[:1024],
        "parse_mode": "HTML",
    }

    try:
        with open(image_path, "rb") as img:
            resp = requests.post(url, data=data, files={"photo": img}, timeout=20)
        if resp.status_code == 200:
            print("Telegram chart photo sent successfully.")
            return True

        print(f"sendPhoto failed ({resp.status_code}): {resp.text} — retrying without HTML...")
        data.pop("parse_mode", None)
        with open(image_path, "rb") as img:
            fb_resp = requests.post(url, data=data, files={"photo": img}, timeout=20)
        return fb_resp.status_code == 200
    except Exception as exc:
        print(f"Telegram sendPhoto error: {exc}")
        return False


def send_document(file_path: str, caption: str = "") -> bool:
    """Sends a file (e.g., lossless PNG chart) to Telegram without JPEG compression."""
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("Telegram credentials missing.")
        return False

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendDocument"
    data = {
        "chat_id": TELEGRAM_CHAT_ID,
        "caption": caption[:1024],
        "parse_mode": "HTML",
    }

    try:
        with open(file_path, "rb") as f:
            resp = requests.post(url, data=data, files={"document": f}, timeout=25)
        if resp.status_code == 200:
            print("Telegram lossless PNG document sent successfully.")
            return True

        print(f"sendDocument failed ({resp.status_code}): {resp.text} — retrying without HTML...")
        data.pop("parse_mode", None)
        with open(file_path, "rb") as f:
            fb_resp = requests.post(url, data=data, files={"document": f}, timeout=25)
        return fb_resp.status_code == 200
    except Exception as exc:
        print(f"Telegram sendDocument error: {exc}")
        return False
