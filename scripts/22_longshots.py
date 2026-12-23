"""Дешёвые исходы, у которых есть причина стоить дороже.

Что ищет. Исходы по 3-15 центов, про которые что-то ВНЕ цены Polymarket
говорит, что шанс выше:

  1. площадки  — тот же исход на Kalshi стоит заметно дороже;
  2. игроки    — дешёвую сторону покупают кошельки с прибыльной историей.

ИИ (pmlib/judge.py) сверяет, что рынок Kalshi спрашивает ровно о том же, и
пересказывает новости. Его собственная оценка шанса подтверждением НЕ
считается: проверка 22.12 показала, что с итогом она не связана.

Что присылает.
  * Сигнал — сразу, в том же прогоне: сильный (согласны оба источника) и
    средний (один). Перед отправкой данные собираются заново, а если ИИ
    включён, исход сперва смотрит он.
  * «Новых покупок не делать» — причина покупать СЕЙЧАС пропала. Это не совет
    продавать: до 22.12 бот писал «сигнал снят», и все 12 сигналов, которые
    потом выиграли или почти выиграли, были сняты до победы.
  * Итог — когда рынок закрылся: выиграла ставка или проиграла.
  * Сводку раз в сутки — до трёх действующих сигналов и счёт по прошлым.

Чего НЕ обещает. Исход за 5 центов не может иметь «высокий шанс»: на 23 тысячах
закрытых рынков такие исходы сбывались в 4-5% случаев (README, раздел 2).
Лучшее, что здесь можно найти, — исход, у которого шанс 10-15% вместо 5%.
Восемь-девять таких ставок из десяти всё равно проиграют. Поэтому в каждом
сообщении это сказано прямо, а журнал data/live/signals.csv копит факты,
по которым видно, работает ли отбор вообще.

Сколько работы за прогон. Запросы и ИИ не бесплатны, поэтому отбор идёт
воронкой:
  все дешёвые -> ~16 самых «оживших» (рост цены, всплеск оборота)
              -> по ним собираются новости, площадки, игроки
              -> у кого есть подтверждение, данные собираются заново
              -> их и возможные совпадения с Kalshi смотрит ИИ: до 3 за прогон
                 и не больше PM_AI_PER_DAY в сутки.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pmlib import book, judge, sources  # noqa: E402
from pmlib.api import Api, ApiError, GAMMA, fetch_open  # noqa: E402
from pmlib.econ import DEFAULT_FEE_RATE, taker_fee_per_share  # noqa: E402
from pmlib.notify import Telegram, esc  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
pulse = import_module("21_pulse")      # общий код: список рынков, разбор дат
_f, _end_ts = pulse._f, pulse._end_ts

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "data/out/longshots_state.json"
LOG = ROOT / "data/live/signals.csv"
# p_est — прежняя «оценка бота» из ответа ИИ, заполнена только в строках до 22.12.
# pv — цена исхода на Kalshi; gone_* — когда пропала причина покупать, почём
# тогда можно было продать и почему: без этого не проверить, стоит ли держать.
LOG_COLS = ["ts", "kind", "strength", "cid", "side", "cost", "mkt", "p_ai",
            "p_est", "sources", "question", "result", "pv", "gone_ts",
            "gone_bid", "gone_why"]

# --- что считать дешёвым исходом ----------------------------------------
P_LO, P_HI = 0.03, 0.15   # цена входа; ниже 3c переплата на входе 20-70%
MAX_SPREAD = 0.02         # абсолютный спред
MAX_SPREAD_REL = 0.35     # и относительно цены: 2c спреда при цене 4c — много
MIN_VOL24 = 1000.0        # $ оборота за сутки
# Для уже присланного сигнала отбор мягче: прогон старых правил по истории
# 22–25.11 показал, что сигналы снимались и оттого, что спред на час
# расширялся с 2¢ до 2.5¢ или суточный оборот проседал ниже $1000. Это шум,
# а не новость. Границы цены 3–15¢ остаются жёсткими: выход за них — новость.
MAX_SPREAD_KEEP = 0.03
MAX_SPREAD_REL_KEEP = 0.5
MIN_VOL24_KEEP = 300.0
# До 22.12 было 60 дней. Почти все дешёвые исходы конца года — «до 31 декабря»:
# после закрытия на 3 января в 60 дней укладывалось 9 исходов вместо 58, в 120
# дней — 25. Плата за это — деньги в ставке заняты дольше, и бот об этом пишет.
MIN_DAYS, MAX_DAYS = 1.0, 120.0
LONG_DAYS = 45.0          # с этого срока в сообщении напоминание о замороженных деньгах
OFFER_ENOUGH = 100.0      # $ в продаже по лучшей цене, после которых цену похуже не пишем
# gamma отдаёт не больше ~2100 рынков на запрос, поэтому срок делится на окна
WINDOWS = ((MIN_DAYS, 60.0), (60.0, MAX_DAYS))
# Здесь слухи цену не двигают: спорт считают букмекеры, курс и погоду — модели.
SKIP_CATS = ("sports", "crypto", "weather")
_PRICE_LEVEL = re.compile(
    r"(?:\b(?:close|closes|finish|finishes|settle|settles)\s+(?:above|below|at)\b)"
    # «(LOW)»/«(HIGH)» между глаголом и суммой: «Gold (GC) dip to (LOW) $3,000»
    r"|(?:\b(?:dip|drop|fall|rise|reach|hit)s?\s+(?:to\s+)?(?:\([^)]*\)\s*)?\$)"
    r"|(?:\b(?:above|below|over|under)\s+\$[\d,.]+)"
    r"|(?:\bFDV\b)|(?:\bmarket cap(?:italization)?\b)|(?:\ball[- ]time high\b)"
    # кассовые сборы в границах: «Opening Weekend Box Office be between $300m…»
    r"|(?:\bbox office\b[^?]*\d)"
    # любая величина в границах: «Ornn H200 Index be between $6.00 and $6.50»,
    # «total domestic gross … between $300M and $320M». Даты («between January 5
    # and January 10») сюда не попадают: там перед «and» стоит не число
    r"|(?:\bbetween\s+\$?\d[\d.,]*(?:\s?(?:%|[kmbt]|thousand|million|billion|"
    r"trillion))?\s+and\s+\$?\d)"
    # счётчики и уровни: число твитов, доходность облигаций — та же история,
    # что с курсами: исход решает цифра, а не новость
    r"|(?:\btweets?\b)|(?:\byield\b)"
    # число постов: «post 20-39 Truth Social posts», «200+ posts». Нужен
    # диапазон или «+» перед словом — просто «Will Trump post about…» проходит
    r"|(?:\b\d[\d,]*\s*(?:[-–]\s*\d[\d,]*|\+)\s+(?:[\w']+\s+){0,3}posts?\b)"
    # чужие шансы: «Ossoff's nomination odds dip to 10%» — исход решает цена
    # другого рынка, а не новость
    r"|(?:\b(?:odds|chances?)\b[^?]{0,40}?\b(?:dip|drop|fall|rise|reach|hit|"
    r"climb|exceed|surge)\w*\s+(?:to\s+|above\s+|below\s+)?\d[\d.]*\s*%)"
    # макростатистика и рейтинги: «CPI MoM -0.3% or lower», «inflation reach
    # 4.5%», «approval rating hit 35%» — исход решает опубликованная цифра.
    # Ставка ФРС сюда не входит: её решает заседание, а не публикация
    r"|(?:\b(?:CPI|PCE|GDP|inflation|unemployment|jobless|payrolls?|"
    r"approval rating|favorability)\b[^?]*?\d[\d.]*\s*%)"
    # Чарты и рейтинги по данным: Netflix, Billboard, Spotify, поиск Google,
    # доли OpenRouter. Их считают открытые счётчики, за которыми следит и
    # рынок, а Kalshi торгует теми же чартами, отсюда «подтверждения» в 1–2
    # тика. 14.11–04.12 такие рынки дали 6 из 12 закрывшихся средних и
    # сильных сигналов, и все шесть проиграли
    r"|(?:(?:\btop\b|#\d+|\bnumber (?:one|two|three|\d+)\b)[^?]{0,40}"
    r"\b(?:netflix|spotify|box office|app store)\b)"
    r"|(?:\bbillboard\b)|(?:\bhot 100\b)"
    r"|(?:\bmost searched\b)|(?:\bsearched (?:person|people)\b)"
    r"|(?:\bopenrouter\b[^?]*\bshare\b)", re.I)

# --- сколько работы за прогон --------------------------------------------
N_EVIDENCE = 12           # самых «оживших» — на сбор подтверждений
N_ROTATE = 4              # плюс столько давно не проверявшихся: за пару суток
                          # через сбор проходит весь список, а не одна верхушка
EV_TTL_H = 3.0            # подтверждения свежее этого не пересобираются — кроме
                          # исходов, которые тянут на сигнал: их данные всегда из
                          # этого прогона. Прежде сигнал уходил и по старым: 3 из 7
                          # проверенных — по цене Kalshi, которой там не было уже
                          # 2, 11 и 24 часа
EV_KEEP_H = 36.0          # старше — не учитываются вовсе
HOT_MAX = 12              # столько исходов с подтверждением пересобираем за прогон
NEWS_FRESH_H = 72.0       # заголовки старше в сообщение не попадают
AI_TTL_H = 24.0           # ответ ИИ живёт сутки...
AI_MOVED = 0.25           # ...если цена не ушла на четверть
AI_STALE_H = 72.0         # через трое суток спрашиваем заново в любом случае


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "").strip() or default)
    except ValueError:
        return default


AI_PER_RUN = _env_int("PM_AI_PER_RUN", 3)
# потолок зависит от провайдера: у Claude его держит цена (6 в сутки),
# у бесплатного OpenRouter — 50 запросов в сутки (16 оценок с запасом на повторы)
AI_PER_DAY = _env_int("PM_AI_PER_DAY", judge.default_per_day())
AI_TIME_S = 360.0         # дольше на ИИ за прогон не тратим: бесплатные модели
                          # бывают медленными, а у задания в Actions 15 минут
DIGEST_HOUR_UTC = _env_int("PM_DIGEST_HOUR_UTC", 9)
DIGEST_TOP = 3
SCORE_MIN_N = 150         # меньше закрытых исходов — итог в сводке с оговоркой.
                          # Столько ставок по 5¢ нужно, чтобы отличить шанс 10%
                          # от 5% (econ.n_bets_to_detect). Прежний порог 30 снял
                          # оговорку, когда весь плюс держался на семи победах

# --- что слать сразу, не дожидаясь сводки --------------------------------
ALERT_LEVEL = 1           # с какой силы: 1 — средние и сильные, 2 — только сильные
MISS_RUNS = 2             # нет столько прогонов подряд — «новых покупок не делать».
                          # Один прогон без подтверждения бывает случайным:
                          # площадка не ответила, цена качнулась через порог
HIT_RUNS = 2              # новый СРЕДНИЙ сигнал объявляется, только если держится
                          # столько прогонов подряд. 26.11–04.12 девять средних
                          # прожили один прогон: сообщение «новый» и через два
                          # часа «снят» — читать их было незачем. Сильный (два
                          # источника) уходит сразу
SEEN_GAP_H = 2.5          # «подряд» — если прошлый раз он был не раньше этого
GONE_PER_MSG = 8          # рынков в одном сообщении: предел Telegram — 4096 знаков
COOLDOWN_H = 48.0         # снятый сигнал не объявляется заново раньше этого, если
                          # не стал сильнее. При 12 часах за 23–25.11 бот около семи
                          # раз заново объявил рынки, которые сам же снимал

# --- когда источник считается «за» ---------------------------------------
# Источников два: Kalshi и прибыльные кошельки. До 22.12 был третий — оценка ИИ.
# На 183 рынках она никак не связана с итогом (корреляция −0.03), все пять
# закрывшихся сигналов «по новостям» проиграли. «ИИ против» тоже не помогал:
# погасил 19 исходов, подтверждённых Kalshi, а сумма их цен выросла с 1.26 до
# 3.09. Дважды модель дала 90–95% при рынке 8–12%, и с покупкой одного кошелька
# вышел «сильный сигнал, оценка 44%, ставить 9% банка».
VENUE_RATIO = 1.3         # другая площадка даёт на 30% больше цены входа
VENUE_LOWER = 0.75        # а если на четверть меньше здешней — это предупреждение
VENUE_SIM = 0.6           # без ИИ: рынок «тот же», если слова совпали на 60%
VENUE_DAYS = 3.0          # ...и срок отличается не больше чем на три дня
VENUE_MAX_RATIO = 3.0     # ...и цена там не выше здешней втрое
VENUE_MAX_GAP = 0.10      # (или на 10 п.п. — что больше): иначе вопрос не тот
# Порог входа и порог удержания разные. Цены здесь 3–15¢ и ходят шагом 1¢,
# поэтому при одном пороге сигнал включался и выключался от одного тика:
# RFK Jr. по 3.0¢ против 4% на Kalshi — ×1.33, сигнал; по 3.1¢ — ×1.29, снят.
# За 3,5 дня 23–25.11 так ушло 28 сигналов и 25 снятий. Присланный сигнал
# теперь держится, пока источник выше мягкого порога, а новый требует ещё и
# запаса не меньше тика: разница меньше 1¢ — это шум стакана, а не находка.
VENUE_KEEP = 1.15         # вместо VENUE_RATIO
TICK = 0.01               # шаг цены; покупатели на Kalshi могут дать на тик меньше
MIN_GAP = TICK            # новый сигнал: Kalshi дороже цены входа хотя бы на тик
# Подтверждением считается только площадка с настоящими деньгами.
# На Manifold деньги игровые: его цена показывается, но в счёт не идёт.
REAL_MONEY = ("Kalshi",)

STRENGTH_RU = {2: "сильный", 1: "средний", 0: "слабый"}


# ------------------------------------------------------------------ отбор

def category(m: dict) -> str:
    """Категория по feeType площадки: sports_fees_v3 -> sports."""
    mt = re.match(r"[a-z]+", str(m.get("feeType") or ""))
    return mt.group(0) if mt else "other"


def _fee_rate(m: dict) -> float:
    fs = m.get("feeSchedule")
    if m.get("feesEnabled") is False or not isinstance(fs, dict):
        return 0.0
    return _f(fs.get("rate"), DEFAULT_FEE_RATE)


def _is_yes_no(m: dict) -> bool:
    try:
        o = json.loads(m.get("outcomes") or "[]")
    except (TypeError, ValueError):
        return False
    return [str(x).strip().lower() for x in o] == ["yes", "no"]


def _token(m: dict, yes: bool) -> str:
    """Номер нашей стороны в стакане; пусто — в ответе gamma его нет."""
    try:
        return str(json.loads(m.get("clobTokenIds") or "[]")[0 if yes else 1])
    except (TypeError, ValueError, IndexError):
        return ""


def offer(api: Api, c: dict) -> dict | None:
    """Сколько нашей стороны продаётся прямо сейчас. None — узнать не удалось.

    px — лучшая цена продажи, usd — на сколько долларов по ней продают, near —
    на сколько не дороже чем на тик. 24.12 у 30 из 87 дешёвых исходов по лучшей
    цене продавали меньше чем на $5, а сообщение об этом молчало.
    """
    if not c.get("token"):
        return None
    try:
        b = book.parse(api.book(c["token"]))
    except (ApiError, requests.RequestException, AttributeError, KeyError,
            TypeError, ValueError) as e:
        # без этой строки сообщение остаётся верным, держать его незачем
        print(f"  ! стакан «{c['q'][:50]}»: {type(e).__name__}", flush=True)
        return None
    if b.best_ask is None:
        return {"px": None, "usd": 0.0, "near": 0.0}
    eps = 1e-9                               # 0.05 + 0.01 в двоичной записи < 0.06
    return {"px": b.best_ask, "usd": b.ask_depth_usd(b.best_ask + eps),
            "near": b.ask_depth_usd(b.best_ask + TICK + eps)}


def select(raw: list[dict], now: float, watching: set[str] = frozenset()) -> list[dict]:
    """Дешёвые стороны живых рынков. У рынка в диапазон попадает одна сторона.

    watching — ключи присланных сигналов: для них спред и оборот проверяются
    по мягким порогам (*_KEEP).
    """
    # Остальные исходы того же события — подсказка ИИ, как рынок понимает
    # вопрос. 22.11 модель дала 80% исходу «ровно одно повышение ставки»,
    # хотя по соседним исходам видно, что рынок ждёт два.
    by_event: dict[str, list[tuple[str, str, float]]] = {}
    for m in raw:
        eid = str(((m.get("events") or [{}])[0]).get("id") or "")
        b, s = _f(m.get("bestBid")), _f(m.get("bestAsk"))
        # у мёртвого стакана бид 0.001 и аск 0.999: середина 0.5 ничего не значит
        mid = (b + s) / 2.0 if b > 0.002 and s < 0.998 else _f(m.get("lastTradePrice"))
        if eid and mid == mid:
            by_event.setdefault(eid, []).append(
                (str(m.get("conditionId")),
                 str(m.get("groupItemTitle") or m.get("question") or ""), mid))
    out = []
    for m in raw:
        cid, q = m.get("conditionId"), str(m.get("question") or "")
        if not cid or not m.get("enableOrderBook") or m.get("acceptingOrders") is False:
            continue
        if pulse._HIGHFREQ.search(q) or _PRICE_LEVEL.search(q):
            continue
        cat = category(m)
        if cat in SKIP_CATS or m.get("sportsMarketType") or not _is_yes_no(m):
            continue
        bid, ask = _f(m.get("bestBid")), _f(m.get("bestAsk"))
        if not (bid > 0.002 and ask < 0.998):
            continue
        vol24 = _f(m.get("volume24hr"), 0.0)
        end = str(m.get("endDate") or "")
        days = (_end_ts(end) - now) / 86400.0
        watched = {f"{cid}|YES", f"{cid}|NO"} & set(watching)
        if vol24 < (MIN_VOL24_KEEP if watched else MIN_VOL24) \
                or not (MIN_DAYS <= days <= MAX_DAYS):
            continue
        spread, mid = ask - bid, (bid + ask) / 2.0
        for yes in (True, False):
            # купить НЕТ значит продать ДА: цена НЕТ = 1 - лучший бид по ДА
            px = ask if yes else 1.0 - bid
            if not (P_LO <= px <= P_HI):
                continue
            keep = f"{cid}|{'YES' if yes else 'NO'}" in watched
            if (spread > (MAX_SPREAD_KEEP if keep else MAX_SPREAD)
                    or spread / px > (MAX_SPREAD_REL_KEEP if keep else MAX_SPREAD_REL)):
                continue
            if not keep and vol24 < MIN_VOL24:
                continue                 # мягкий оборот — только для присланной стороны
            rate = _fee_rate(m)
            chg1 = _f(m.get("oneDayPriceChange"), 0.0)
            chg7 = _f(m.get("oneWeekPriceChange"), 0.0)
            ev = (m.get("events") or [{}])[0]
            slug, ev_slug = m.get("slug") or "", ev.get("slug") or ""
            c = {
                "cid": str(cid), "q": q, "yes": yes,
                "side": "ДА" if yes else "НЕТ",
                "key": f"{cid}|{'YES' if yes else 'NO'}",
                "px": px, "rate": rate,
                "cost": px + taker_fee_per_share(px, rate),
                "mkt": mid if yes else 1.0 - mid,
                "d1": chg1 if yes else -chg1,
                "d7": chg7 if yes else -chg7,
                "vol24": vol24, "vol1wk": _f(m.get("volume1wk"), 0.0),
                "days": days, "end": end, "cat": cat,
                "desc": str(m.get("description") or ""),
                "eid": str(ev.get("id") or ""),
                "event_title": str(ev.get("title") or ""),
                "siblings": [(lbl, p) for k, lbl, p in sorted(
                    by_event.get(str(ev.get("id") or ""), []), key=lambda x: -x[2])
                    if k != str(cid)][:12],
                "min_size": _f(m.get("orderMinSize"), 5.0),
                "token": _token(m, yes),
                "url": (f"https://polymarket.com/event/{ev_slug}/{slug}"
                        if ev_slug and slug else
                        f"https://polymarket.com/event/{ev_slug or slug}"),
            }
            c["score1"] = score1(c)
            out.append(c)
    return out


def _clip(x: float, lo: float, hi: float) -> float:
    return min(max(x, lo), hi)


def score1(c: dict) -> float:
    """Насколько исход «ожил» — по данным, которые уже есть в списке рынков.

    Рост цены дешёвой стороны и всплеск оборота — то, как на рынке выглядит
    слух. Это не сигнал, а только повод потратить запросы на проверку.
    """
    rel1 = _clip(c["d1"] / max(c["mkt"] - c["d1"], 0.005), -0.5, 2.0)
    rel7 = _clip(c["d7"] / max(c["mkt"] - c["d7"], 0.005), -0.5, 2.0)
    surge = c["vol24"] / max(c["vol1wk"] / 7.0, 1.0)
    return (rel1 + 0.3 * rel7 + 0.5 * _clip(math.log2(max(surge, 1e-6)), -1.0, 3.0)
            + 0.15 * math.log10(max(c["vol24"], 1.0)))


# ---------------------------------------------------------- подтверждения

def gather(api: Api, c: dict, wallets: dict, ai: dict | None = None) -> dict:
    """Свежие новости, чужие площадки и крупные покупки по одному исходу.

    Рынок Kalshi, который ИИ уже опознал как тот же вопрос, запрашивается по
    тикеру напрямую, даже если поиск его в этот раз не выдал. ok — ответили ли
    оба источника подтверждений: по сбою связи сигнал не снимают.
    """
    query = sources.search_query(c["q"])
    known = (ai or {}).get("venue") or {}
    keep = [known] if known.get("ticker") else None
    # источники друг от друга не зависят, поэтому спрашиваются одновременно
    with ThreadPoolExecutor(3) as ex:
        f_venues = ex.submit(sources.venues, c["q"], query, keep)
        f_whales = ex.submit(sources.whales, api, c["cid"], c["yes"], wallets)
        f_news = ex.submit(sources.news, query)
        (venues, venues_ok), whales, news = (
            f_venues.result(), f_whales.result(), f_news.result())
    return {"ts": time.time(), "news": news, "venues": venues, "whales": whales,
            "ok": venues_ok and whales.get("ok", True)}


def _smart_usd(w: dict, key: str) -> float:
    return sum(s["usd"] for s in (w.get(key) or []))


def venue_plausible(c: dict, pv: float) -> bool:
    """Может ли чужой рынок с такой ценой быть тем же вопросом.

    Разрыв в разы между площадками не живёт: это почти наверняка другой или
    перевёрнутый вопрос («уйдёт ли» против «останется ли»). Так «Altman out
    as CEO?» за 4c совпал по словам с рынком на 93%. Проверка действует и
    тогда, когда совпадение подтвердил ИИ: слабая модель ошибается так же.
    """
    return pv <= max(VENUE_MAX_RATIO * c["mkt"], c["mkt"] + VENUE_MAX_GAP)


def venue_bid(c: dict, v: dict, pv: float) -> float:
    """По какой цене нашу сторону готовы КУПИТЬ на той площадке.

    Середина между покупкой и продажей при широком разбросе ничего не значит:
    бид 1c и аск 11c дают «6%», хотя платить столько никто не готов. Настоящее
    расхождение — когда тамошние покупатели дают не меньше здешней цены входа.
    """
    bid, ask = v.get("bid", v["prob"]), v.get("ask", v["prob"])
    # pv ближе к цене ДА того рынка — значит, наша сторона там тоже ДА
    same_side = abs(pv - v["prob"]) <= abs(pv - (1.0 - v["prob"]))
    return bid if same_side else 1.0 - ask


def venue_guess(c: dict, ev: dict) -> tuple[dict, float] | None:
    """Без ИИ: похожий рынок другой площадки и его оценка нашей стороны.

    Грубо и намеренно строго: слова совпали, срок почти тот же, числа
    условия те же и ни одно имя не подменено (sources.same_terms). «Тот же
    вопрос до конца года» вместо «до 30 ноября» сюда не пройдёт.

    Берётся самая похожая из подходящих строк. Если её цена невероятна, это
    отказ, а не повод взять следующую: прежде бот шёл дальше по списку, и
    «Anthropic — лучшая модель» (на Kalshi 58%, отброшено как «втрое дороже»)
    подтвердился строкой «OpenAI», у которой цена оказалась ближе к нашей.
    """
    end = _end_ts(c["end"])
    for v in ev.get("venues") or []:          # от похожих к непохожим
        if v["sim"] < VENUE_SIM or not v.get("close"):
            continue
        close = _end_ts(v["close"] + "T00:00:00")
        if not (close == close) or abs(close - end) > VENUE_DAYS * 86400.0:
            continue
        if not sources.same_terms(c["q"], v["title"]):
            continue
        pv = v["prob"] if c["yes"] else 1.0 - v["prob"]
        return (v, pv) if venue_plausible(c, pv) else None
    return None


def _same_row(a: dict, b: dict) -> bool:
    if a.get("ticker") and b.get("ticker"):
        return a["ticker"] == b["ticker"]
    return a.get("venue") == b.get("venue") and a.get("title") == b.get("title")


def ai_venue(c: dict, ev: dict | None, ai: dict) -> tuple[dict, float] | None:
    """Рынок площадки, который ИИ признал тем же исходом, — по СВЕЖЕЙ цене.

    Из записи ИИ берётся только, какой это рынок и какая там наша сторона, а
    цена — из последнего сбора данных. Нет рынка в данных — нет и
    подтверждения: цена из самой записи к этому времени устарела.
    Слабая модель тоже путает участников, поэтому и её выбор проходит
    ту же проверку чисел и имён, что и грубая догадка.
    """
    v0 = ai.get("venue")
    if not v0 or not sources.same_terms(c["q"], v0.get("title") or ""):
        return None
    vp = float(ai["venue_side_prob"])
    same_side = abs(vp - v0["prob"]) <= abs(vp - (1.0 - v0["prob"]))
    v = next((x for x in (ev or {}).get("venues") or [] if _same_row(x, v0)), None)
    if v is None:
        return None
    pv = v["prob"] if same_side else 1.0 - v["prob"]
    return (v, pv) if venue_plausible(c, pv) else None


def maybe_match(c: dict, ev: dict | None) -> bool:
    """Есть ли на Kalshi рынок, который МОЖЕТ оказаться тем же вопросом и дороже.

    Только такие исходы, кроме готовых сигналов, стоит показывать ИИ: его дело —
    узнать тот же вопрос там, где слова совпали не полностью. Сторона там
    может быть обратной, поэтому проверяются обе.
    """
    for v in (ev or {}).get("venues") or []:
        if v["venue"] in REAL_MONEY and sources.same_terms(c["q"], v["title"]) and any(
                pv >= VENUE_RATIO * c["cost"] and pv - c["cost"] >= MIN_GAP
                and venue_plausible(c, pv) for pv in (v["prob"], 1.0 - v["prob"])):
            return True
    return False


def score2(c: dict, ev: dict, now: float) -> float:
    """Очередь к ИИ: кто «ожил» и уже имеет бесплатные подтверждения."""
    w = ev.get("whales") or {}
    s = c["score1"] + min(w.get("for_usd", 0.0) / 3000.0, 1.0)
    sf, sa = _smart_usd(w, "smart_for"), _smart_usd(w, "smart_against")
    if sf > sa:
        s += 1.5
    elif sa > 0:
        s -= 1.0
    g = venue_guess(c, ev)
    if g and g[1] >= VENUE_RATIO * c["cost"]:
        s += 1.5
    fresh = sum(1 for x in ev.get("news") or []
                if x.get("ts") and now - x["ts"] < 48 * 3600.0)
    return s + min(fresh / 4.0, 1.0)


def assess(c: dict, ev: dict | None, ai: dict | None, keep: str = "") -> dict:
    """Проверяет оба источника и считает, сколько из них «за».

    keep — источники, которые уже подтвердили присланный сигнал («venue»,
    «whales», «venue+whales»; пусто — сигнал ещё не прислан). Для них действует
    мягкий порог удержания (VENUE_KEEP), иначе на ценах 3–15¢ сигнал включался
    и выключался от одного тика. Остальные проверяются по порогу входа: 23.12
    сигнал по кошельку (ФРС, 12.1¢) стал в отчёте «сильным» при 14% на Kalshi —
    мягкий порог засчитал источник, который сигнал никогда не подтверждал.

    Покупка кошелька не считается, если на Kalshi тот же исход не дороже, чем
    здесь: два рынка с настоящими деньгами согласны, что цена верная. 22.12 так
    ушёл сигнал по 15.1¢ при 14–14.5% на Kalshi (venue_no).

    Оценка ИИ (p_ai) здесь только записывается: ни «за», ни «против» она не
    голосует и на ориентир в сообщении не влияет.
    """
    ev = ev or {}
    w = ev.get("whales") or {}
    cost = c["cost"]
    ratio, gap, slack = ((VENUE_KEEP, 0.0, TICK) if "venue" in keep
                         else (VENUE_RATIO, MIN_GAP, 0.0))
    a: dict = {"p_ai": ai["p"] if ai else None, "venue": None, "pv": None,
               "venue_exact": False}
    # ИИ смотрел — верим только рынку, который он опознал; нет — грубая сверка
    g = ai_venue(c, ev, ai) if ai else venue_guess(c, ev)
    if g:
        a["venue"], a["pv"], a["venue_exact"] = g[0], g[1], bool(ai)
    a["venue_ok"] = (a["pv"] is not None and a["pv"] >= ratio * cost
                     and a["pv"] - cost >= gap
                     and a["venue"]["venue"] in REAL_MONEY
                     and venue_bid(c, a["venue"], a["pv"]) >= cost - slack)
    # тик запаса у присланного — чтобы он не мигал от одного шага цены
    a["venue_no"] = (a["pv"] is not None and a["venue"]["venue"] in REAL_MONEY
                     and a["pv"] <= cost - (TICK if "whales" in keep else 0.0))

    a["smart_for"] = _smart_usd(w, "smart_for")
    a["smart_against"] = _smart_usd(w, "smart_against")
    a["n_smart"] = len(w.get("smart_for") or [])
    a["whales_ok"] = a["smart_for"] > 0 and a["smart_for"] > a["smart_against"]

    # повод присмотреться есть, даже если Kalshi кошельку возражает: тот ли это
    # рынок, сперва должен проверить ИИ, а цена там может измениться
    a["lead"] = a["venue_ok"] or a["whales_ok"]
    whales_count = a["whales_ok"] and not a["venue_no"]
    a["level"] = int(a["venue_ok"]) + int(whales_count)
    a["sources"] = "+".join(k for k, ok in (("venue", a["venue_ok"]),
                                            ("whales", whales_count)) if ok)
    # ориентир для сообщения — только цена на Kalshi и только если она «за»
    a["guide"] = a["pv"] if a["venue_ok"] else None
    a["ratio"] = (a["guide"] if a["guide"] is not None else c["mkt"]) / cost
    return a


# --------------------------------------------------------------- сообщения

def pct(p: float) -> str:
    v = p * 100.0
    if v < 1.0:
        return "меньше 1%"
    return f"{v:.0f}%" if v >= 10 else f"{v:.1f}%".replace(".0%", "%")


def cents(p: float) -> str:
    return f"{p * 100:.1f}".rstrip("0").rstrip(".") + "¢"


def offer_lines(c: dict) -> list[str]:
    """Сколько можно купить по названной цене — строкой, если стакан известен."""
    o = c.get("offer")
    if not o:
        return []
    if o["px"] is None:
        return ["В продаже сейчас ничего нет — только своей лимитной заявкой."]

    def usd(x: float) -> str:
        return "меньше чем на $1" if x < 1.0 else f"на ${x:,.0f}"

    s = f"В продаже сейчас: по {cents(o['px'])} — {usd(o['usd'])}"
    # банк здесь — десятки долларов: если хватает и по лучшей, дальше не важно
    if o["usd"] < OFFER_ENOUGH and o["near"] >= o["usd"] + 1.0:
        s += f", всего не дороже {cents(o['px'] + TICK)} — {usd(o['near'])}"
    return [s + " (без комиссии)."]


def why_lines(c: dict, ai: dict | None, a: dict) -> list[str]:
    """Причины простыми словами — по строке на источник, которому есть что сказать."""
    L = []
    if a["venue"] is not None and a["pv"] is not None:
        v = a["venue"]
        word = "тот же исход" if a["venue_exact"] else "похожий рынок"
        name = (f'<a href="{esc(v["url"])}">{esc(v["venue"])}</a>'
                if v.get("url") else esc(v["venue"]))
        if v["venue"] not in REAL_MONEY:
            name += " (игровые деньги)"
        if a["venue_ok"] or a["pv"] >= VENUE_RATIO * c["cost"]:
            tail = "" if a["venue_ok"] else " — в счёт не идёт"
            L.append(f"• <b>{name}:</b> {word} там оценивают в {pct(a['pv'])} "
                     f"(здесь {pct(c['mkt'])}){tail}")
        elif a["pv"] < VENUE_LOWER * c["mkt"]:
            # площадка, где исход стоит дешевле, — довод против, а не за
            L.append(f"• ⚠ <b>{name}:</b> {word} там оценивают ниже — "
                     f"в {pct(a['pv'])} (здесь {pct(c['mkt'])})")
        elif v["venue"] in REAL_MONEY:
            # до 24.12 такая цена не показывалась вовсе, и по сигналу одного
            # кошелька не было видно, что Kalshi его не поддерживает
            L.append(f"• <b>{name}:</b> {word} там оценивают в {pct(a['pv'])} "
                     f"(здесь {pct(c['mkt'])}) — разница мала, в счёт не идёт")
    if a["smart_for"] > 0:
        n = a["n_smart"]
        who = "кошелёк" if n == 1 else "кошелька" if n < 5 else "кошельков"
        verb = "купил" if n == 1 else "купили"
        L.append(f"• <b>Игроки:</b> {n} {who} с прибыльной историей {verb} эту "
                 f"сторону на ${a['smart_for']:,.0f} за двое суток")
    if ai:
        # Слова ИИ полезно прочитать, поэтому строка есть всегда, когда он
        # смотрел исход. Его процента здесь нет: он ничего не предсказывает.
        why = esc(ai.get("reason") or "") or "пояснения модель не дала"
        L.append(f"• <b>Что в новостях</b> (пересказ ИИ, в счёт не идёт): {why}")
    return L


def news_lines(c: dict, ev: dict | None, now: float, n: int = 2) -> list[str]:
    """Свежие заголовки по теме — когда ИИ их не оценивал, судить читателю.

    Поиск по словам приносит и постороннее («Tesla» в новости про Lucid),
    поэтому заголовок берётся, только если в нём или в его анонсе есть
    минимум два значимых слова вопроса.
    """
    q = sources.stems(sources.search_query(c["q"]))
    need = min(2, len(q))
    out = []
    for x in (ev or {}).get("news") or []:
        if not x.get("ts") or now - x["ts"] > NEWS_FRESH_H * 3600.0:
            continue
        text = x["title"] + " " + (x.get("snippet") or "")
        if not need or len(q & sources.stems(text)) < need:
            continue
        src = f" — {esc(x['source'])}" if x.get("source") else ""
        out.append(f"   «{esc(x['title'][:120])}»{src}")
        if len(out) >= n:
            break
    return ["• <b>Свежие новости</b> (бот их не оценивал):"] + out if out else []


def signal_message(c: dict, ev: dict | None, ai: dict | None, a: dict,
                   now: float, upgraded: bool = False) -> str:
    """Сообщение о сигнале, сильном или среднем. Уходит сразу, как найден."""
    p = a["guide"]
    if p is not None:
        guide = f", на {esc(a['venue']['venue'])} этот исход стоит <b>{pct(p)}</b>"
    else:
        guide = "; своей оценки у бота нет"      # подтверждают только игроки
    if a["level"] >= 2:
        head = "🎯 <b>Сильный сигнал</b>" + (
            " — был средним, подтвердился вторым источником" if upgraded
            else " — согласны оба источника")
    else:
        head = "🟡 <b>Средний сигнал</b> — подтверждает один источник"
    L = [head, f"<b>{esc(c['q'])}</b>", "",
         f"Ставка: <b>{c['side']} по {cents(c['cost'])}</b> — выплата "
         f"{1.0 / c['cost']:.0f}×", *offer_lines(c),
         f"Рынок даёт {pct(c['mkt'])}{guide}", "",
         "<b>Почему рынок может ошибаться:</b>"]
    L += why_lines(c, ai, a)
    if not ai:
        L += news_lines(c, ev, now)
    risks = []
    if ai and ai.get("risk"):
        risks.append(esc(ai["risk"]))
    if a["smart_against"] > 0:
        risks.append(f"Прибыльные кошельки покупали и обратную сторону — "
                     f"на ${a['smart_against']:,.0f}.")
    if risks:
        L += ["", "<b>Что может пойти не так:</b> " + " ".join(risks)]
    lose = _clip(round((1.0 - (p if p is not None else c["mkt"])) * 10), 1, 9)
    # Совет «четверть Келли» убран 22.12: при банке в $10–20 он давал несколько
    # центов, меньше минимальной заявки, а от ошибочной оценки ИИ — 9–10% банка.
    size = float(c.get("min_size") or 5.0)
    L += ["", f"Честно о шансах: даже при верной оценке такая ставка "
              f"проигрывает примерно в {lose:.0f} случаях из 10.",
          f"Наименьшая лимитная заявка — {size:.0f} долей, около "
          f"${size * c['cost']:.2f}; покупка сразу по рынку — обычно от $1.",
          f"До конца: {c['days']:.0f} дн. · оборот за сутки ${c['vol24']:,.0f}"]
    if c["days"] >= LONG_DAYS:
        L.append("Срок долгий: деньги будут заняты до закрытия рынка или до продажи.")
    L += ["", f'<a href="{esc(c["url"])}">Открыть рынок</a>',
          "<i>Это оценка, а не рекомендация. Решение за тобой. Если причина "
          "покупать пропадёт, бот напишет, а когда рынок закроется — пришлёт "
          "итог.</i>"]
    return "\n".join(L)


def why_gone(prev: dict, m: dict | None, c: dict | None,
             asm: dict | None) -> dict:
    """Почему причины покупать больше нет и почём исход сейчас.

    m — рынок из свежего списка (None: его там нет), c — он же как кандидат
    (None: не прошёл отбор), asm — его оценка в этом прогоне (None: не оценён).

    Возвращает why (причина), px (почём купить), bid (почём продать) и bad —
    True, если источник не просто замолчал, а теперь говорит обратное.
    """
    def res(why: str, bad: bool = False) -> dict:
        return {"why": why, "px": px, "bid": sell, "bad": bad}

    px = sell = None
    if m is None:
        # присланные рынки, выпавшие из общего списка, запрашиваются отдельно
        # (fetch_open), поэтому отсутствие здесь значит именно закрытие
        return res("торги закрыты, итог ещё не объявлен")
    bid, ask = _f(m.get("bestBid")), _f(m.get("bestAsk"))
    if bid == bid and ask == ask:
        px, sell = (ask, bid) if prev.get("yes") else (1.0 - bid, 1.0 - ask)
    if c is None:
        if px is not None and px > P_HI:
            return res(f"цена выросла — дороже {cents(P_HI)} бот не ищет")
        if px is not None and px < P_LO:
            return res(f"цена упала ниже {cents(P_LO)}")
        days = (_end_ts(str(m.get("endDate") or "")) - time.time()) / 86400.0
        if days < MIN_DAYS:
            return res("до конца рынка осталось меньше суток")
        if days > MAX_DAYS:
            return res(f"срок рынка перенесли: до конца больше {MAX_DAYS:.0f} дней")
        return res("мал оборот или широк спред — по хорошей цене не войти")
    if asm is None:
        return res("по рынку не удалось собрать свежие данные")
    if asm["pv"] is not None and asm["pv"] < VENUE_LOWER * c["mkt"]:
        return res(f"{asm['venue']['venue']} теперь оценивает этот исход ниже — "
                   f"в {pct(asm['pv'])}, здесь {pct(c['mkt'])}", bad=True)
    if asm["smart_against"] > asm["smart_for"]:
        return res(f"прибыльные кошельки теперь покупают обратную сторону — на "
                   f"${asm['smart_against']:,.0f} против ${asm['smart_for']:,.0f}",
                   bad=True)
    if asm["whales_ok"] and asm["venue_no"]:
        return res(f"на {asm['venue']['venue']} этот исход не дороже — "
                   f"{pct(asm['pv'])}, а купить здесь стоит {cents(c['cost'])}")
    # Причина — про тот источник, на котором держался сигнал. Иначе сигнал
    # по кошелькам «пропадал» из-за цены Kalshi, которая его не подтверждала.
    if "venue" not in str(prev.get("src") or ""):
        return res("за двое суток новых покупок от прибыльных кошельков нет")
    if asm["pv"] is None:
        return res("такого же рынка на Kalshi бот больше не находит")
    return res(f"цены сошлись: {asm['venue']['venue']} даёт {pct(asm['pv'])}, "
               f"здесь {pct(c['mkt'])}")


def gone_message(items: list[tuple[dict, dict]]) -> str:
    """«Новых покупок не делать» — по одному или списком.

    До 22.12 это называлось «сигнал снят» и читалось как совет выйти. Проверка:
    на 38 сигналах продажа в этот момент дала бы −$6 при $1 на каждый, а
    удержание до конца +$57. Поэтому сообщение говорит только о НОВЫХ покупках.
    """
    def body(prev: dict, g: dict) -> list[str]:
        now_s = (f", сейчас купить — {cents(g['px'])}, продать — "
                 f"{cents(max(g['bid'], 0.0)) if g['bid'] > 0 else 'некому'}"
                 if g["px"] is not None else "")
        return [f"<b>{esc(prev.get('q') or '')}</b>",
                f"{prev.get('side') or 'Ставка'}: при сигнале было "
                f"{cents(float(prev.get('cost') or 0.0))}{now_s}.",
                f"Почему: {esc(g['why'])}.",
                f'<a href="{esc(prev.get("url") or "")}">Открыть рынок</a>']

    n_bad = sum(1 for _p, g in items if g["bad"])
    if len(items) == 1:
        head = ("❗ <b>Источник теперь говорит обратное</b> — новых покупок не делать"
                if n_bad else "⚪ <b>Новых покупок не делать</b>")
        L = [head, ""] + body(*items[0])
    else:
        L = [f"⚪ <b>Новых покупок не делать: {len(items)}</b>"]
        for i, (prev, g) in enumerate(items, 1):
            b = body(prev, g)
            L += ["", f"{i}. {'❗ ' if g['bad'] else ''}{b[0]}"] + b[1:]
        if n_bad:
            L += ["", "❗ — источник теперь говорит обратное."]
    L += ["", "<i>Это не совет продавать уже купленное: оно ещё может сыграть. "
              "Итог бот пришлёт, когда рынок закроется.</i>"]
    return "\n".join(L)


def results_message(rows: list[dict]) -> str:
    """Итог по закрывшимся рынкам: rows — первая запись журнала на каждый исход."""
    def line(r: dict) -> str:
        cost, side = float(r["cost"]), "ДА" if r["side"] == "YES" else "НЕТ"
        tail = {"win": f"каждый $1 превратился в ${1.0 / cost:.2f}",
                "half": f"рынок поделён пополам, каждый $1 — это ${0.5 / cost:.2f}",
                }.get(r["result"], "ставка сгорела")
        return f"{side} по {cents(cost)} — {tail}."

    icon = {"win": "✅", "half": "➗"}
    if len(rows) == 1:
        r = rows[0]
        word = {"win": "ставка выиграла", "half": "ставка вернулась частично"}.get(
            r["result"], "ставка проиграла")
        return "\n".join([f"{icon.get(r['result'], '❌')} <b>Итог: {word}</b>",
                          f"<b>{esc(r['question'])}</b>", line(r)])
    n_win = sum(1 for r in rows if r["result"] == "win")
    L = [f"🏁 <b>Закрылось рынков: {len(rows)}, выиграло {n_win}</b>"]
    for r in rows:
        L += ["", f"{icon.get(r['result'], '❌')} <b>{esc(r['question'])}</b>", line(r)]
    return "\n".join(L)


def update_signals(rated: list[tuple], sent: dict, now: float,
                   ready=lambda t: True, unsure=frozenset()) -> list[tuple]:
    """Что изменилось с прошлого прогона. Меняет `sent`, возвращает события.

    ("new", t)    сигнал появился — t это (кандидат, данные, ИИ, оценка);
    ("up", t)     средний стал сильным;
    ("gone", key) причины покупать нет MISS_RUNS прогонов подряд.

    Раньше в Telegram сразу уходили только сильные, а средние ждали суточной
    сводки. За сутки цена и новости успевают смениться, поэтому теперь сразу
    уходит всё от ALERT_LEVEL и выше, а о том, что причина пропала, сообщается
    отдельно — иначе старое сообщение звало бы покупать по ушедшей цене.

    У присланного сигнала мягкий порог действует только для источников из его
    поля src (см. assess), поэтому рост level значит, что порог входа прошёл
    новый источник: об этом и сообщается «усилился». Сила в сводке берётся из
    того же level и с сообщениями не расходится. ready(t) — можно ли
    объявлять: данные собраны в этом прогоне, а при включённом ИИ исход
    посмотрел и он. unsure — рынки, по которым источник не ответил.
    """
    events: list[tuple] = []
    live = {t[0]["key"]: t for t in rated if t[3]["level"] >= ALERT_LEVEL}
    for key, t in live.items():
        c, asm = t[0], t[3]
        entry = int(asm["level"])
        prev = sent.get(key)
        if prev and prev.get("active"):
            prev["miss"], prev["ts"] = 0, now
            if ready(t):
                # подтвердивший однажды дальше держится на мягком пороге
                was = str(prev.get("src") or "").split("+")
                prev["src"] = "+".join(k for k in ("venue", "whales")
                                       if k in was or k in asm["sources"])
                if entry > int(prev.get("level") or 0):
                    prev["level"] = entry
                    events.append(("up", t))
            continue
        if entry < ALERT_LEVEL or not ready(t):
            continue                      # не дотягивает до входа или ждёт ИИ
        if prev and now - float(prev.get("gone_ts") or 0) < COOLDOWN_H * 3600.0 \
                and entry <= int(prev.get("level") or 0):
            continue                      # недавно отменён и сильнее не стал
        # Одно событие — один сигнал. Исходы одного события связаны: выиграть
        # может только один, а бывает, что это одна ставка с разных сторон.
        # 23.11 ушли два сильных сигнала на одно решение ФРС, 01.12 бот вёл
        # сразу два исхода «Человека года TIME». Второй объявляется, только
        # если он сильнее уже присланного.
        eid = str(c.get("eid") or "")
        if eid and any(v.get("active") and v.get("eid") == eid and k != key
                       and entry <= int(v.get("level") or 0)
                       for k, v in sent.items()):
            continue
        sent[key] = {"ts": now, "active": True, "miss": 0, "level": asm["level"],
                     "cost": round(c["cost"], 4), "cid": c["cid"], "yes": c["yes"],
                     "side": c["side"], "q": c["q"], "url": c["url"], "eid": eid,
                     "src": asm["sources"]}
        events.append(("new", t))
    for key, prev in sent.items():
        if not prev.get("active") or key in live:
            continue
        if str(prev.get("cid")) in unsure:
            continue                      # источник не ответил — промах не считаем
        prev["miss"] = int(prev.get("miss") or 0) + 1
        if prev["miss"] >= MISS_RUNS:
            prev["active"], prev["gone_ts"], prev["ts"] = False, now, now
            events.append(("gone", key))
    return events


def digest_message(rows: list[tuple], n_cands: int, n_strong: int,
                   ai_on: bool, card: str, now: float) -> str:
    """Сводка: только средние и сильные — у слабых нет причины вне цены.

    Слабые раньше занимали свободные места и размывали сводку (16.11 таких
    было два из трёх). Если показать нечего — так и сказано, но счёт по
    прошлым сигналам приходит всё равно.
    """
    if not rows:
        return ("📋 <b>Дешёвые исходы за сутки:</b> сегодня ничего стоящего. "
                f"Просмотрено исходов по {cents(P_LO)}–{cents(P_HI)}: {n_cands}, "
                f"ни у одного нет подтверждения вне цены.\n\n{card}")
    L = ["📋 <b>Дешёвые исходы за сутки</b>",
         f"Просмотрено исходов по {cents(P_LO)}–{cents(P_HI)}: {n_cands}. "
         f"Сильных сигналов: {n_strong}."]
    for i, (c, ev, ai, a) in enumerate(rows, 1):
        L += ["", f"{i}. <b>{esc(c['q'])}</b>",
              f"{c['side']} по {cents(c['cost'])} (выплата {1.0 / c['cost']:.0f}×) · "
              f"рынок {pct(c['mkt'])} · <b>{STRENGTH_RU[a['level']]}</b>",
              *offer_lines(c)]
        L += why_lines(c, ai, a)
        if not ai:
            L += news_lines(c, ev, now)
        L.append(f'<a href="{esc(c["url"])}">Открыть рынок</a> · '
                 f'до конца {c["days"]:.0f} дн.')
    L += ["", card, "",
          "<i>Источников два: Kalshi и прибыльные кошельки. «Сильный» — согласны "
          "оба, «средний» — один. " + ("Новости пересказывает ИИ, в счёт они не "
          "идут. " if ai_on else "") + "Это оценки, а не рекомендации.</i>"]
    return "\n".join(L)


# --------------------------------------------------- журнал и итог сигналов

def log_load() -> list[dict]:
    if not LOG.exists():
        return []
    with LOG.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def log_save(rows: list[dict]) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def log_add(rows: list[dict], kind: str, c: dict, a: dict, now: float) -> bool:
    """Запись о присланном. Каждый сигнал — своей строкой, в том числе повторный.

    До 22.12 повторные объявления не записывались: из 68 сигналов в журнале
    не хватало 28. Исход в сводке одинаков весь день — там повтор не нужен.
    """
    side = "YES" if c["yes"] else "NO"
    if kind == "digest" and any(r["cid"] == c["cid"] and r["side"] == side
                                and r["kind"] == kind for r in rows):
        return False
    rows.append({
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
        "kind": kind, "strength": STRENGTH_RU[a["level"]],
        "cid": c["cid"], "side": side,
        "cost": f"{c['cost']:.4f}", "mkt": f"{c['mkt']:.4f}",
        "p_ai": "" if a["p_ai"] is None else f"{a['p_ai']:.4f}", "p_est": "",
        "sources": a["sources"], "question": c["q"], "result": "",
        "pv": "" if a["pv"] is None else f"{a['pv']:.4f}",
    })
    return True


def log_gone(rows: list[dict], prev: dict, g: dict, now: float) -> None:
    """Когда пропала причина покупать и почём тогда можно было продать."""
    side = "YES" if prev.get("yes") else "NO"
    for r in reversed(rows):
        if r["cid"] == prev.get("cid") and r["side"] == side and r["kind"] != "digest":
            if not r.get("gone_ts"):
                r["gone_ts"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now))
                r["gone_bid"] = "" if g["bid"] is None else f"{max(g['bid'], 0.0):.4f}"
                r["gone_why"] = g["why"]
            return


def log_resolve(api: Api, rows: list[dict]) -> list[dict]:
    """Проставляет итог закрывшимся рынкам. Возвращает строки, где он появился."""
    open_cids = sorted({r["cid"] for r in rows if not r.get("result")})
    done: list[dict] = []
    for i in range(0, len(open_cids), 20):
        try:
            # Без closed=true gamma отдаёт по condition_ids только ОТКРЫТЫЕ рынки:
            # закрытого в ответе просто нет. До 25.11 из-за этого журнал не
            # получил ни одного итога, хотя закрылось 7 присланных исходов.
            got = api.get(f"{GAMMA}/markets",
                          [("condition_ids", x) for x in open_cids[i:i + 20]]
                          + [("limit", 50), ("closed", "true")])
        except ApiError:
            continue
        for m in got or []:
            if not m.get("closed"):
                continue
            try:
                pr = [float(x) for x in json.loads(m.get("outcomePrices") or "[]")]
            except (TypeError, ValueError):
                continue
            if sorted(pr) != [0.0, 1.0] and pr != [0.5, 0.5]:
                continue             # итог ещё не объявлен
            for r in rows:
                if r["cid"] == m.get("conditionId") and not r.get("result"):
                    v = pr[0] if r["side"] == "YES" else pr[1]
                    r["result"] = "win" if v == 1.0 else "half" if v == 0.5 else "lose"
                    done.append(r)
    return done


def first_rows(rows: list[dict]) -> list[dict]:
    """По одной строке на исход — первая: по ней и считается цена входа."""
    first: dict[tuple, dict] = {}
    for r in rows:
        first.setdefault((r["cid"], r["side"]), r)
    return list(first.values())


def _group(r: dict) -> str:
    src = r.get("sources") or ""
    if "venue" in src and "whales" in src:
        return "Kalshi и кошельки"
    return ("Kalshi" if "venue" in src else "кошельки" if "whales" in src
            else "новости (больше не источник)")


def scorecard(rows: list[dict]) -> str:
    """Счёт по закрывшимся сигналам — рядом с тем, что обещала сама цена.

    Без этого сравнения «выиграло 7, итог +$56» выглядит доказательством, хотя
    весь плюс дают несколько побед. Поэтому показаны ещё ожидание по цене и
    итог без трёх лучших ставок. Слабые исходы сигналами не были и не считаются.
    """
    sig = [r for r in first_rows(rows) if r["strength"] != "слабый"]
    done = [r for r in sig if r.get("result")]
    if not sig:
        return ("<b>Как сыграли прошлые сигналы:</b> их ещё не было, счёт "
                "появится, когда рынки начнут закрываться.")
    if not done:
        return (f"<b>Как сыграли прошлые сигналы:</b> пока ни один из "
                f"{len(sig)} присланных исходов не закрылся.")

    def gain(r: dict) -> float:
        return {"win": 1.0, "half": 0.5}.get(r["result"], 0.0) / float(r["cost"]) - 1.0

    def money(x: float) -> str:
        return f"{'+' if x >= 0 else '−'}${abs(x):.0f}"

    def part(name: str, x: list[dict]) -> str:
        wins = sum(1 for r in x if r["result"] == "win")
        hope = sum(float(r["mkt"]) for r in x)
        return (f"• {name}: закрылось {len(x)}, выиграло {wins} (цена обещала "
                f"{hope:.1f}), итог {money(sum(map(gain, x)))}")

    L = ["<b>Как сыграли прошлые сигналы</b> (если ставить $1 на каждый и держать "
         "до конца):"]
    names = ("Kalshi и кошельки", "Kalshi", "кошельки", "новости (больше не источник)")
    for name in names:
        x = [r for r in done if _group(r) == name]
        if x:
            L.append(part(name, x))
    g = sorted(map(gain, done))
    total = f"Всего {money(sum(g))}"
    if len(g) > 3:
        total += f", а без трёх лучших ставок {money(sum(g[:-3]))}"
    L.append(f"{total}. Ещё не закрылось: {len(sig) - len(done)}.")
    if len(done) < SCORE_MIN_N:
        L.append(f"<i>Это не доказательство: чтобы отличить удачу от верного отбора, "
                 f"нужно около {SCORE_MIN_N} закрытых ставок, а не {len(done)}.</i>")
    return "\n".join(L)


# ----------------------------------------------------------------- состояние

def state_load() -> dict:
    try:
        st = json.loads(STATE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        st = {}
    for k in ("ev", "ai", "sent", "wallets", "seen"):
        if not isinstance(st.get(k), dict):
            st[k] = {}
    return st


def state_save(st: dict, now: float) -> None:
    """Сохраняет кэш, выбрасывая устаревшее, чтобы файл не рос вечно."""
    def fresh(d: dict, hours: float) -> dict:
        return {k: v for k, v in d.items()
                if now - float(v.get("ts") or 0) < hours * 3600.0}

    st["ev"] = fresh(st["ev"], 72.0)
    st["ai"] = fresh(st["ai"], 14 * 24.0)
    st["sent"] = fresh(st["sent"], 14 * 24.0)
    st["seen"] = fresh(st["seen"], 24.0)
    st["wallets"] = fresh(st["wallets"], sources.WALLET_TTL_H)
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(st, ensure_ascii=False, separators=(",", ":")),
                     encoding="utf-8")


def ai_needed(c: dict, old: dict | None, now: float, watched: bool = False) -> bool:
    """Нужен ли новый ответ ИИ. watched — по исходу уже прислан сигнал.

    У присланного ИИ уже опознал рынок Kalshi, а цена на нём обновляется без
    ИИ, поэтому заново его не спрашиваем.
    """
    if not old:
        return True
    if watched:
        return False
    age_h = (now - float(old.get("ts") or 0)) / 3600.0
    if age_h >= AI_STALE_H:
        return True
    moved = abs(c["cost"] - float(old.get("cost") or c["cost"])) / c["cost"]
    return age_h >= AI_TTL_H and moved >= AI_MOVED


def ai_fresh(c: dict, rec: dict | None, now: float, watched: bool = False) -> bool:
    """Можно ли объявлять сигнал с этим ответом ИИ: он есть и не устарел.

    Пересказ новостей, сделанный при другой цене, — уже не о нынешней ставке.
    Прежде сигналу хватало любого ответа моложе 72 часов: 27.11 «Bolsonaro»
    ушёл с 70-часовым (тогда 4.7¢, при сигнале 7.3¢), 04.12 «MBS» — с
    68-часовым (7.1¢ против 4.3¢).
    """
    return rec is not None and not ai_needed(c, rec, now, watched)


# --------------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true",
                    help="ничего не отправлять, показать сообщения в консоли")
    ap.add_argument("--digest", action="store_true",
                    help="собрать сводку сейчас, не дожидаясь её часа")
    ap.add_argument("--no-ai", action="store_true",
                    help="не обращаться к ИИ, даже если ключ задан")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):       # консоль Windows не знает «¢»
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    now = time.time()
    today = time.strftime("%Y-%m-%d", time.gmtime(now))
    api = Api(min_interval=0.06)
    # для стакана перед отправкой: он не обязателен, и долго ждать его нельзя
    quick = Api(min_interval=0.06, timeout=10, retries=2)
    st = state_load()

    # gamma отдаёт не больше ~2100 рынков. Без окна дат это были самые
    # торгуемые рынки вообще (04.12 — от $1300 в сутки), и порог оборота $1000
    # фактически не действовал. С окнами по сроку видны все нужные рынки.
    def iso(t: float) -> str:
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))

    raw: list[dict] = []
    have: set[str] = set()
    for lo, hi in WINDOWS:
        for m in pulse.fetch_markets(api, {"end_date_min": iso(now + lo * 86400.0),
                                           "end_date_max": iso(now + hi * 86400.0)}):
            k = str(m.get("conditionId"))
            if k not in have:            # рынок ровно на границе двух окон
                have.add(k)
                raw.append(m)
    if not raw:
        print("! gamma не отдала ни одного рынка")
        return 1
    # Исходы, по которым сигнал уже прислан: для них отбор и пороги мягче, а
    # данные обновляются первыми и в каждом прогоне — именно про них надо
    # вовремя узнать, что ситуация изменилась.
    watching = {k for k, v in st["sent"].items() if v.get("active")}
    # присланные, которых нет в списке, запрашиваются по одному (см. fetch_open)
    lost = sorted({str(st["sent"][k].get("cid")) for k in watching} - have)
    found, unsure = fetch_open(api, lost)
    raw += found
    if lost:
        print(f"присланных вне общего списка: {len(lost)}, из них открыты: "
              f"{len(found)}, не проверены: {len(unsure)}", flush=True)
    cands = select(raw, now, watching)
    cands.sort(key=lambda c: -c["score1"])
    print(f"живых рынков: {len(raw)} | дешёвых исходов: {len(cands)}", flush=True)

    # --- 1. подтверждения: верхушка по активности + давно не проверявшиеся
    def ev_age(c: dict) -> float:
        return now - float((st["ev"].get(c["cid"]) or {}).get("ts") or 0)

    fresh: set[str] = set()     # собраны в этом прогоне, оба источника ответили
    failed: set[str] = set()    # собрать не удалось: ни объявлять, ни снимать нельзя

    def refresh(items: list[dict]) -> int:
        """Собирает данные заново; за прогон каждый рынок — не больше раза."""
        n = 0
        for c in items:
            if c["cid"] in fresh or c["cid"] in failed:
                continue
            n += 1
            try:
                ev = gather(api, c, st["wallets"], st["ai"].get(c["key"]))
            except Exception as e:                  # noqa: BLE001
                # один сломанный рынок не должен отменять остальные
                print(f"  ! сбор по «{c['q'][:50]}»: {type(e).__name__}: {e}", flush=True)
                failed.add(c["cid"])
                continue
            if ev["ok"]:
                st["ev"][c["cid"]] = ev
                fresh.add(c["cid"])
                # в записях до 22.12 нет тикера; без него рынок пропадал бы,
                # как только поиск Kalshi его не выдаст
                rec = st["ai"].get(c["key"]) or {}
                if rec.get("venue") and not rec["venue"].get("ticker"):
                    rec["venue"] = next((v for v in ev["venues"]
                                         if _same_row(v, rec["venue"])), rec["venue"])
            else:
                # Прежние данные не затираем пустыми: по ним исход останется
                # кандидатом, и следующий прогон спросит источник снова.
                failed.add(c["cid"])
        return n

    watch = [c for c in cands if c["key"] in watching]
    rest = sorted(cands[N_EVIDENCE:], key=lambda c: -ev_age(c))
    n_got = refresh(watch + [c for c in cands[:N_EVIDENCE] + rest[:N_ROTATE]
                             if ev_age(c) > EV_TTL_H * 3600.0])

    def ev_of(c: dict) -> dict | None:
        ev = st["ev"].get(c["cid"])
        return ev if ev and now - float(ev.get("ts") or 0) < EV_KEEP_H * 3600.0 else None

    def ai_of(c: dict) -> dict | None:
        ai = st["ai"].get(c["key"])
        if not ai or c["key"] in watching:
            return ai                    # у присланного нужен лишь опознанный рынок
        # старый пересказ новостей хуже, чем никакой
        return ai if now - float(ai.get("ts") or 0) < AI_STALE_H * 3600.0 else None

    known = [c for c in cands if ev_of(c)]
    for c in known:
        c["score2"] = score2(c, ev_of(c), now)
    known.sort(key=lambda c: -c["score2"])

    def hot(c: dict) -> bool:
        """Есть ли повод для сигнала — по ответу ИИ или по грубой сверке."""
        ev = ev_of(c)
        return any(assess(c, ev, x)["lead"] for x in (ai_of(c), None))

    # Данные прошлых прогонов годятся, чтобы заметить исход, но не чтобы звать
    # покупать: за три часа цена на Kalshi успевает уйти. Всё, что тянет на
    # сигнал, собирается заново — и сейчас, и в следующем прогоне, поэтому
    # «держится два прогона» проверяется по двум разным ценам, а не по одной.
    n_hot = refresh([c for c in known if hot(c)][:HOT_MAX])
    if failed:
        print(f"! источники не ответили по {len(failed)} исходам", flush=True)
    print(f"подтверждения собраны по {n_got} исходам, перепроверено "
          f"кандидатов в сигналы: {n_hot}", flush=True)
    # ждут ИИ: по свежим данным прошли бы как сигнал, но он их ещё не смотрел
    pending = {c["key"] for c in known
               if c["key"] not in watching and c["cid"] in fresh
               and not ai_fresh(c, st["ai"].get(c["key"]), now)
               and assess(c, ev_of(c), None)["lead"]}
    # очередь к ИИ: ждущие сигналы, затем присланные, о которых он ещё не
    # говорил, затем возможные совпадения с Kalshi. Прочие ему не показываем.
    queue = [c for c in known if c["key"] in pending or c["key"] in watching
             or maybe_match(c, ev_of(c))]
    queue.sort(key=lambda c: (0 if c["key"] in pending else
                              1 if c["key"] in watching else 2, -c["score2"]))

    # --- 2. ИИ: тот же ли вопрос на Kalshi и что в новостях, в пределах бюджета
    ai_on = judge.available() and not a.no_ai
    ai_free = ai_on and judge.is_free()
    day = st.get("ai_day") or {}
    if day.get("day") != today:
        day = {"day": today, "n": 0, "usd": 0.0}
    if ai_on:
        # Суточный потолок раздаётся по часам: иначе он кончался бы в первые
        # два прогона после полуночи, и на новость в середине дня не оставалось.
        # Ждущий и уже присланный сигналы идут вне этой раскладки, в пределах
        # суточного потолка: иначе ждущий ждал бы ответа по нескольку часов.
        hour_now = time.gmtime(now).tm_hour
        paced = math.ceil(AI_PER_DAY * (hour_now + 1) / 24.0)
        used = 0
        t_ai = time.time()
        for c in queue:
            if (used >= AI_PER_RUN or int(day["n"]) >= AI_PER_DAY
                    or time.time() - t_ai > AI_TIME_S):
                break
            watched = c["key"] in watching
            if ai_fresh(c, st["ai"].get(c["key"]), now, watched=watched):
                continue
            if c["key"] not in pending and not watched and int(day["n"]) >= paced:
                continue
            refresh([c])                 # и ИИ должен видеть свежие цены
            ev = ev_of(c)
            if c["cid"] not in fresh or not (c["key"] in pending or watched
                                             or maybe_match(c, ev)):
                continue
            try:
                r = judge.estimate(c, ev)
            except judge.JudgeOff as e:
                print(f"! ИИ выключен до конца прогона: {e}", flush=True)
                break
            used += 1
            day["n"] = int(day["n"]) + 1
            if r is None:
                continue
            day["usd"] = float(day["usd"]) + r["usd"]
            # сам рынок площадки, а не его номер: список к следующему прогону
            # пересоберётся, и номер укажет на другой рынок
            r["venue"] = ev["venues"][r["venue_index"]] if r["venue_index"] >= 0 else None
            st["ai"][c["key"]] = dict(r, ts=now, cost=c["cost"])
            print(f"  ИИ: {r['p'] * 100:.1f}% ({r['confidence']}) при цене "
                  f"{c['cost'] * 100:.1f}¢ — {c['q'][:60]} [{r['model']}]", flush=True)
            # пояснение — в отчёт прогона: без него по истории не проверить,
            # в каком сообщении модель промолчала
            print(f"      {r['reason'][:140] or 'без пояснения'}", flush=True)
        spent = "бесплатно" if ai_free else f"~${float(day['usd']):.3f}"
        print(f"ИИ ({judge.model()}): за сутки {day['n']} оценок из "
              f"{AI_PER_DAY}, {spent}", flush=True)
    else:
        print("ИИ не используется: " + ("флаг --no-ai" if a.no_ai else
                                        "не задан ключ OPENROUTER_API_KEY "
                                        "или ANTHROPIC_API_KEY"), flush=True)
    st["ai_day"] = day

    # --- 3. сводим источники
    rated = []
    for c in known:
        ev, ai = ev_of(c), ai_of(c)
        asm = assess(c, ev, ai)
        entry = asm["level"]
        if c["key"] in watching:           # присланный держится на мягких порогах
            asm = assess(c, ev, ai, keep=str(st["sent"][c["key"]].get("src") or ""))
        asm["entry_level"] = entry
        rated.append((c, ev, ai, asm))

    # Сколько прогонов подряд исход держится на уровне сигнала (по порогам
    # входа). В пробном прогоне счёт не трогаем: иначе ручной --dry засчитался
    # бы как лишний прогон.
    seen = st["seen"] if not a.dry else copy.deepcopy(st["seen"])
    for c, _ev, _ai, asm in rated:
        if asm["entry_level"] >= ALERT_LEVEL and c["cid"] in fresh:
            s = seen.get(c["key"]) or {}
            again = now - float(s.get("ts") or 0) < SEEN_GAP_H * 3600.0
            seen[c["key"]] = {"n": int(s.get("n") or 0) + 1 if again else 1, "ts": now}

    def ready(t: tuple) -> bool:
        """Можно ли объявлять: данные из этого прогона, ИИ (если включён) смотрел."""
        c = t[0]
        if c["cid"] not in fresh:
            return False
        return not ai_on or ai_fresh(c, t[2], now, watched=c["key"] in watching)

    def confirmed(t: tuple) -> bool:
        """Новый средний сигнал держится HIT_RUNS прогонов подряд (сильный — сразу)."""
        c, asm = t[0], t[3]
        return (c["key"] in watching or asm["entry_level"] >= 2
                or int((seen.get(c["key"]) or {}).get("n") or 0) >= HIT_RUNS)

    def announce(t: tuple) -> bool:
        return ready(t) and confirmed(t)

    # При равной силе вперёд идут исходы, которые ИИ уже смотрел: у них есть
    # объяснение, и совпадение с Kalshi проверено.
    rated.sort(key=lambda t: (-t[3]["level"], 0 if t[2] else 1,
                              -t[3]["ratio"], -t[0]["score2"]))
    strong = [t for t in rated if t[3]["level"] == 2 and announce(t)]
    waiting = {t[0]["key"] for t in rated if t[0]["key"] not in watching
               and t[3]["level"] >= ALERT_LEVEL and not ready(t)}
    unconfirmed = {t[0]["key"] for t in rated if t[0]["key"] not in watching
                   and t[3]["level"] >= ALERT_LEVEL and ready(t) and not confirmed(t)}
    print(f"оценено: {len(rated)} | сильных: {len(strong)} | средних: "
          f"{sum(1 for t in rated if t[3]['level'] == 1 and announce(t))} | ждут ИИ: "
          f"{len(waiting)} | ждут повтора: {len(unconfirmed)} | с оценкой ИИ: "
          f"{sum(1 for t in rated if t[2])}", flush=True)
    # Верх списка — в отчёт прогона: по нему видно, что бот думает о рынках,
    # даже когда в Telegram ничего не ушло.
    for c, _ev, ai, asm in rated[:6]:
        told = (f"ИИ {ai['p'] * 100:.1f}% ({ai['confidence']}) "
                f"[{ai.get('model', '?')}]" if ai else "ИИ не смотрел")
        if asm["pv"] is not None:
            told = f"{asm['venue']['venue']} {asm['pv'] * 100:.1f}% | {told}"
        note = "; ".join(x for x in ("ждёт ИИ или свежих данных" if c["key"] in waiting else "",
                                     "ждёт повтора" if c["key"] in unconfirmed else "",
                                     "прислан" if c["key"] in watching else "") if x)
        note = f" ({note})" if note else ""
        print(f"  {STRENGTH_RU[asm['level']]:8s} {c['side']:3s} {c['cost'] * 100:4.1f}¢ "
              f"рынок {c['mkt'] * 100:4.1f}% | {told} | "
              f"{asm['sources'] or 'без подтверждений'}{note} | {c['q'][:70]}",
              flush=True)
    # Кому возразила Kalshi — тоже в отчёт: по истории видно, верно ли правило
    for c, _ev, _ai, asm in rated:
        if asm["whales_ok"] and asm["venue_no"]:
            print(f"  не шлём: {c['side']} {c['cost'] * 100:.1f}¢ — кошельки «за», но "
                  f"Kalshi {asm['pv'] * 100:.1f}%, не дороже | {c['q'][:70]}", flush=True)

    tg = None if a.dry else Telegram()
    log = log_load()
    closed = log_resolve(api, log)
    if closed:
        print(f"закрылось прошлых сигналов: {len(first_rows(closed))}", flush=True)

    n_fail = 0

    def out(text: str) -> bool:
        """Отправляет сообщение. False — не ушло, и событие надо повторить.

        Прежде сбой Telegram посреди прогона ронял скрипт до сохранения
        состояния: отправленное до сбоя ушло бы повторно, а остальное ждало
        бы следующего прогона вслепую. Теперь неотправленное просто не
        отмечается отправленным и повторяется в следующем прогоне.

        Исключение — сообщение, которое Telegram отклонил по существу
        («Bad Request»: слишком длинное, битая разметка). Повтор дал бы тот же
        отказ каждый час без конца, поэтому оно пропускается с записью в отчёт.
        """
        nonlocal n_fail
        if a.dry:
            print("\n" + "-" * 70 + "\n" + re.sub(r"<[^>]+>", "", text))
            return True
        for attempt in (1, 2):
            try:
                tg.send(text)
                return True
            except (requests.RequestException, RuntimeError, ValueError) as e:
                # Текст сетевой ошибки содержит адрес запроса с токеном бота, а
                # отчёт уходит в открытый репозиторий: печатаем только тип.
                # RuntimeError — ответ самого Telegram, токена в нём нет.
                why = str(e)[:200] if isinstance(e, RuntimeError) else type(e).__name__
                if isinstance(e, RuntimeError) and "bad request" in why.lower():
                    print(f"! Telegram отклонил сообщение, оно пропущено ({why})",
                          flush=True)
                    n_fail += 1
                    return True
                print(f"! Telegram: сообщение не ушло ({why})", flush=True)
                if attempt == 1:
                    time.sleep(5)
        n_fail += 1
        return False

    # --- 4. сигналы — сразу: новые, усилившиеся и те, где причина пропала
    # в пробном прогоне память об отправленном не трогаем: работаем с копией
    sent = st["sent"] if not a.dry else copy.deepcopy(st["sent"])
    before = copy.deepcopy(sent)         # чтобы откатить то, что не удалось отправить

    def undo(key: str) -> None:
        if key in before:
            sent[key] = before[key]
        else:
            sent.pop(key, None)

    by_cid = {str(m.get("conditionId")): m for m in raw}
    cand_by_key = {c["key"]: c for c in cands}
    rated_by_key = {t[0]["key"]: t for t in rated}
    n_sent = 0
    gone: list[tuple] = []
    gone_keys: list[str] = []
    for kind, x in update_signals(rated, sent, now, announce, unsure | failed):
        if kind == "gone":
            prev, t = sent[x], rated_by_key.get(x)
            g = why_gone(prev, by_cid.get(str(prev.get("cid"))),
                         cand_by_key.get(x), t[3] if t else None)
            # рынок закрылся с итогом — о нём скажет отдельное сообщение ниже
            side = "YES" if prev.get("yes") else "NO"
            if any(r["cid"] == prev.get("cid") and r["side"] == side
                   and r.get("result") for r in log):
                continue
            gone.append((prev, g))
            gone_keys.append(x)
            print(f"  -> новых покупок не делать: {str(prev.get('q') or '')[:60]} — "
                  f"{g['why']}", flush=True)
            continue
        c, ev, ai, asm = x
        # что ушло в Telegram — в отчёт прогона: без этого проверить работу
        # бота по истории нельзя (так было при проверке 25.11)
        print(f"  -> {'усилился' if kind == 'up' else 'новый'} "
              f"{STRENGTH_RU[asm['level']]}: {c['side']} {c['cost'] * 100:.1f}¢ | "
              f"{asm['sources']} | {c['q'][:60]}", flush=True)
        c["offer"] = offer(quick, c)
        if not out(signal_message(c, ev, ai, asm, now, upgraded=kind == "up")):
            undo(c["key"])
            continue
        n_sent += 1
        if not a.dry:
            log_add(log, "strong" if asm["level"] >= 2 else "alert", c, asm, now)
    # «Не покупать» — одним сообщением, но порциями: у Telegram предел 4096 знаков,
    # а один рынок занимает до ~350. После перерыва в прогонах их бывает много.
    n_gone = 0
    for i in range(0, len(gone), GONE_PER_MSG):
        if out(gone_message(gone[i:i + GONE_PER_MSG])):
            n_gone += len(gone[i:i + GONE_PER_MSG])
            for prev, g in gone[i:i + GONE_PER_MSG]:
                log_gone(log, prev, g, now)
        else:
            for k in gone_keys[i:i + GONE_PER_MSG]:
                undo(k)

    # Итоги закрывшихся рынков. Не ушло — итог в журнале стирается, и следующий
    # прогон найдёт его и пришлёт снова.
    res = [r for r in first_rows(log)
           if any(x["cid"] == r["cid"] and x["side"] == r["side"] for x in closed)]
    for i in range(0, len(res), GONE_PER_MSG):
        part = res[i:i + GONE_PER_MSG]
        if not out(results_message(part)):
            for r in log:
                if any(r["cid"] == x["cid"] and r["side"] == x["side"] for x in part):
                    r["result"] = ""

    # --- 5. сводка — раз в сутки
    hour = time.gmtime(now).tm_hour
    if a.digest or (st.get("digest_day") != today and hour >= DIGEST_HOUR_UTC):
        # только средние и сильные, прошедшие те же условия, что и сигнал
        # сразу, и не больше одного исхода на событие; rated отсортирован по силе
        top: list[tuple] = []
        eids: set[str] = set()
        for t in rated:
            if t[3]["level"] < 1 or not announce(t):
                continue
            eid = str(t[0].get("eid") or "")
            if eid and eid in eids:
                continue
            eids.add(eid)
            top.append(t)
            if "offer" not in t[0]:          # не присылали в этом же прогоне
                t[0]["offer"] = offer(quick, t[0])
            if len(top) >= DIGEST_TOP:
                break
        if out(digest_message(top, len(cands), len(strong), ai_on,
                              scorecard(log), now)) and not a.dry:
            st["digest_day"] = today
            for c, ev, ai, asm in top:
                log_add(log, "digest", c, asm, now)

    if not a.dry:
        log_save(log)
    state_save(st, now)   # кэш сохраняется и в пробном прогоне: он стоит запросов
    print(f"\nсигналов: новых и усилившихся {n_sent}, причина пропала {n_gone}, "
          f"итогов {len(res)}"
          f"{' (пробный прогон, ничего не послано)' if a.dry else ' — отправлено'}"
          f"{f' | НЕ ушло сообщений: {n_fail}' if n_fail else ''}"
          f" | под наблюдением: {sum(1 for v in sent.values() if v.get('active'))}"
          f" | запросов к Polymarket: {api.n_calls}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
