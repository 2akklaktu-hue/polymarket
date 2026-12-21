"""Сообщение в Telegram о том, что прогон бота упал.

Запускается из pulse.yml, только если какой-то шаг завершился ошибкой. Без
него сбой не отличить от тишины: «бот молчит» и «сигналов нет» выглядят
одинаково.

Только стандартная библиотека: упасть мог и шаг, который ставит зависимости.
Чаще раза в REPEAT_H часов не пишет — цепочка прогонов часовая, и поломка на
сутки дала бы 24 одинаковых сообщения. Отметка лежит в общем файле состояния
longshots_state.json: отдельный файл потребовал бы изменить список путей в
кэше Actions, а с ним бот забыл бы присланные сигналы.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

STATE = Path(__file__).resolve().parents[1] / "data/out/longshots_state.json"
REPEAT_H = 12.0


def load(path: Path) -> dict:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def due(st: dict, now: float) -> bool:
    try:
        return now - float(st.get("alarm_ts") or 0) >= REPEAT_H * 3600.0
    except (TypeError, ValueError):
        return True


def send(token: str, chat: str, text: str) -> bool:
    req = urllib.request.Request(
        f"https://api.telegram.org/bot{token}/sendMessage",
        data=json.dumps({"chat_id": chat, "text": text}).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return bool(json.loads(r.read().decode("utf-8")).get("ok"))
    except (urllib.error.URLError, OSError, ValueError) as e:
        # только тип ошибки: в её тексте бывает адрес запроса с токеном
        print(f"! сообщение о сбое не ушло: {type(e).__name__}")
        return False


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    now = time.time()
    st = load(STATE)
    if not token or not chat:
        print("! нет TELEGRAM_BOT_TOKEN или TELEGRAM_CHAT_ID — писать некуда")
        return 0
    if not due(st, now):
        print(f"о сбое уже сообщалось меньше {REPEAT_H:.0f} ч назад")
        return 0
    url = os.environ.get("RUN_URL", "").strip()
    text = ("⚠️ Прогон бота завершился ошибкой. Сигналы и поправки к ним могли "
            "не прийти. Следующий прогон — примерно через час; если сбой "
            f"повторится, напомню через {REPEAT_H:.0f} часов."
            + (f"\n\nПодробности: {url}" if url else ""))
    if send(token, chat, text):
        st["alarm_ts"] = now
        STATE.parent.mkdir(parents=True, exist_ok=True)
        STATE.write_text(json.dumps(st, ensure_ascii=False, separators=(",", ":")),
                         encoding="utf-8")
        print("сообщение о сбое отправлено")
    return 0


if __name__ == "__main__":
    sys.exit(main())
