"""Правила бота: что считается сигналом, что уходит в Telegram, что в журнал.

Запуск: python -m unittest discover -s tests
Сеть не нужна: Polymarket, Kalshi, ИИ и Telegram подменены.
"""
from __future__ import annotations

import contextlib
import csv
import io
import json
import re
import sys
import tempfile
import time
import unittest
from importlib import import_module
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from pmlib import sources  # noqa: E402

L = import_module("22_longshots")
SNAP = import_module("20_snapshot")
ALARM = import_module("23_alarm")

Q = "Will Howard Lutnick leave the Trump administration before 2027?"
TITLE = "Who will leave the Trump administration before 2027? — Howard Lutnick"


def iso(days: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + days * 86400))


def market(cid="0x1", q=Q, bid=0.045, ask=0.05, days=20.0, vol=5000.0, eid="e1", **k) -> dict:
    return dict({"conditionId": cid, "question": q, "bestBid": bid, "bestAsk": ask,
                 "enableOrderBook": True, "acceptingOrders": True,
                 "outcomes": '["Yes", "No"]', "endDate": iso(days), "volume24hr": vol,
                 "volume1wk": vol * 7, "feeSchedule": {"rate": 0.04}, "slug": "s",
                 "orderMinSize": 5, "events": [{"id": eid, "slug": "ev"}]}, **k)


def row(prob=0.09, title=TITLE, ticker="KX-HLUT", days=20.0, **k) -> dict:
    return dict({"venue": "Kalshi", "title": title, "prob": prob, "bid": prob - 0.005,
                 "ask": prob + 0.005, "close": iso(days)[:10], "url": "u",
                 "ticker": ticker, "sim": 0.9}, **k)


def whales(usd=0.0, against=0.0) -> dict:
    who = lambda x: [{"who": "w", "pnl": 9000, "usd": x}] if x else []  # noqa: E731
    return {"for_usd": usd, "against_usd": against, "n_for": int(usd > 0),
            "n_against": int(against > 0), "smart_for": who(usd),
            "smart_against": who(against), "ok": True}


def evidence(venues=(), w=None, ok=True) -> dict:
    return {"ts": time.time(), "news": [], "venues": list(venues),
            "whales": w or whales(), "ok": ok}


def opinion(p=0.05, venue=None, side_prob=-1.0, conf="medium", age_h=0.0, cost=0.0519) -> dict:
    return {"p": p, "confidence": conf, "news_relevant": True, "venue": venue,
            "venue_side_prob": side_prob, "reason": "Министр остаётся на посту.",
            "risk": "Отставки может не быть.", "model": "m", "usd": 0.0,
            "ts": time.time() - age_h * 3600, "cost": cost}


def cand(**k) -> dict:
    return L.select([market(**k)], time.time())[0]


def plain(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text)


class Rules(unittest.TestCase):
    def test_ai_probability_never_votes(self):
        """22.12: 95% от ИИ и один кошелёк давали «сильный, оценка 44%»."""
        c = cand()
        for p in (0.01, 0.95):
            a = L.assess(c, evidence(w=whales(900)), opinion(p, conf="high"))
            self.assertEqual((a["level"], a["sources"], a["guide"]), (1, "whales", None))
        self.assertEqual(L.assess(c, evidence(), opinion(0.95, conf="high"))["level"], 0)

    def test_kalshi_and_wallets_make_strong(self):
        v = row(0.09)
        a = L.assess(cand(), evidence([v], whales(900)), opinion(0.01, v, 0.09))
        self.assertEqual((a["level"], a["sources"]), (2, "venue+whales"))
        self.assertAlmostEqual(a["guide"], 0.09)

    def test_soft_threshold_only_for_confirmed_source(self):
        """ФРС 23.12: сигнал по кошельку стал «сильным» при 14% против 12.1¢."""
        c, v = cand(), row(0.062)                      # ×1.19: ниже входа, выше удержания
        ai = opinion(0.05, v, 0.062)
        for keep, want in (("", (1, "whales")), ("whales", (1, "whales")),
                           ("venue", (2, "venue+whales"))):
            a = L.assess(c, evidence([v], whales(900)), ai, keep)
            self.assertEqual((a["level"], a["sources"]), want, keep)

    def test_wallet_does_not_count_against_kalshi(self):
        """ФРС 22.12: сигнал ушёл по 15.1¢, хотя на Kalshi исход стоил 14–14.5%."""
        c, v = cand(), row(0.05)                       # цена входа 5.19¢
        ev, ai = evidence([v], whales(900)), opinion(0.05, v, 0.05)
        a = L.assess(c, ev, ai)
        self.assertEqual((a["level"], a["sources"], a["lead"]), (0, "", True))
        self.assertIn("не дороже", L.why_gone({"src": "whales"}, market(), c, a)["why"])
        # другой рынок по мнению ИИ — возражать нечему
        self.assertEqual(L.assess(c, ev, opinion(0.05))["level"], 1)
        # присланный из-за одного тика не отменяется, а из-за двух — да
        self.assertEqual(L.assess(c, ev, ai, "whales")["level"], 1)
        self.assertEqual(L.assess(c, evidence([row(0.04)], whales(900)), ai, "whales")["level"], 0)
        # игровые деньги Manifold не голос ни «за», ни «против»
        m = row(0.05, venue="Manifold")
        self.assertEqual(L.assess(c, evidence([m], whales(900)), opinion(0.05, m, 0.05))["level"], 1)

    def test_kalshi_price_is_fresh_not_from_ai_record(self):
        old, c = row(0.10), cand()
        ai = opinion(0.05, old, 0.10)
        self.assertEqual(L.assess(c, evidence([row(0.055)]), ai)["level"], 0)
        self.assertEqual(L.assess(c, evidence([]), ai)["pv"], None)
        # тот же тикер под другим названием — тот же рынок
        self.assertEqual(L.assess(c, evidence([row(0.09, title="x")]), ai)["level"], 1)

    def test_other_person_is_not_the_same_question(self):
        v = row(0.09, title=TITLE.replace("Howard Lutnick", "Kash Patel"))
        self.assertEqual(L.assess(cand(), evidence([v]), None)["level"], 0)
        self.assertFalse(L.maybe_match(cand(), evidence([v])))
        self.assertTrue(L.maybe_match(cand(), evidence([row(0.09)])))

    def test_level_filter(self):
        bad = ["Will Nvidia’s market capitalization be between $4.00T and $4.50T?",
               "Will \"Avengers\" Opening Weekend Box Office be between $300m and $320m?",
               "Nvidia market cap above 4T?", "Will CPI MoM be 0.3% or lower?",
               "Will \"X\" be the #2 US Netflix movie this week?",
               "Will the Ornn H200 Index be between $6.00 and $6.50 on December 31, 2026?",
               "Will the Fear & Greed Index be between 66 and 75 on February 26?",
               "Will the total domestic gross for \"X\" be between $300M and $320M by May 1?"]
        good = [Q, "Will X resign between January 5 and January 10?",
                "Will there be a deal between 5 January and 10 January?", "Will the Fed increase interest rates by 25 bps after the January meeting?",
                "Russia x Ukraine ceasefire agreement by March 31?"]
        for q in bad:
            self.assertTrue(L._PRICE_LEVEL.search(q), q)
        for q in good:
            self.assertFalse(L._PRICE_LEVEL.search(q), q)

    def test_term_up_to_120_days(self):
        got = [bool(L.select([market(days=d)], time.time())) for d in (0.5, 5, 100, 130)]
        self.assertEqual(got, [False, True, True, False])
        self.assertEqual(L.WINDOWS[0][1], L.WINDOWS[1][0])
        self.assertEqual(L.WINDOWS[-1][1], L.MAX_DAYS)


class Texts(unittest.TestCase):
    def test_signal_text(self):
        c, v = cand(days=100.0), row(0.09)
        ai = opinion(0.73, v, 0.09)
        t = plain(L.signal_message(c, evidence([v]), ai, L.assess(c, evidence([v]), ai),
                                   time.time()))
        self.assertIn("на Kalshi этот исход стоит 9%", t)
        self.assertIn("Министр остаётся на посту", t)
        self.assertIn("5 долей, около $0.26", t)
        self.assertIn("от $1", t)
        self.assertIn("деньги будут заняты", t)
        for word in ("73", "Келли", "оценка бота"):
            self.assertNotIn(word, t)

    def test_near_kalshi_price_is_shown(self):
        c, v = cand(), row(0.06)
        ai = opinion(0.05, v, 0.06)
        ev = evidence([v], whales(900))
        t = plain("\n".join(L.why_lines(c, ai, L.assess(c, ev, ai))))
        self.assertIn("Kalshi: тот же исход там оценивают в 6% (здесь 4.8%) — разница мала", t)

    def test_offer(self):
        """Сколько продаётся: лучший аск у CLOB — последний в списке."""
        def ask(asks, token='["yes", "no"]', yes=True):
            api = mock.Mock()
            api.book.return_value = {"asks": [{"price": p, "size": s} for p, s in asks]}
            c = L.select([market(clobTokenIds=token) if yes else
                          market(bid=0.95, ask=0.955, clobTokenIds=token)], time.time())[0]
            c["offer"] = L.offer(api, c)
            return "".join(L.offer_lines(c)), api.book

        t, book = ask([("0.9", "10"), ("0.06", "3500"), ("0.05", "240")])
        self.assertEqual(t, "В продаже сейчас: по 5¢ — на $12, всего не дороже 6¢ — "
                            "на $222 (без комиссии).")
        book.assert_called_once_with("yes")
        self.assertEqual(ask([("0.06", "3500"), ("0.05", "4000")])[0],
                         "В продаже сейчас: по 5¢ — на $200 (без комиссии).")
        ask([("0.05", "9")], yes=False)[1].assert_called_once_with("no")
        self.assertIn("по 5¢ — меньше чем на $1 (", ask([("0.05", "9")])[0])
        self.assertIn("ничего нет", ask([])[0])
        self.assertEqual(ask([("0.05", "9")], token=None)[0], "")   # номера нет — строки нет

    def test_silent_book_does_not_stop_the_signal(self):
        api, c = mock.Mock(), cand(clobTokenIds='["yes", "no"]')
        with contextlib.redirect_stdout(io.StringIO()):
            for e in (L.ApiError("404"), L.requests.ConnectionError(), ValueError()):
                api.book.side_effect = e
                self.assertIsNone(L.offer(api, c))

    def test_gone_is_not_advice_to_sell(self):
        prev = {"q": Q, "side": "ДА", "yes": True, "cost": 0.05, "url": "u", "src": "venue"}
        c = cand(bid=0.06, ask=0.07)
        g = L.why_gone(prev, market(bid=0.06, ask=0.07), c,
                       L.assess(c, evidence([row(0.07)]), None, keep="venue"))
        self.assertEqual((g["px"], g["bid"], g["bad"]), (0.07, 0.06, False))
        t = plain(L.gone_message([(prev, g)]))
        self.assertIn("Новых покупок не делать", t)
        self.assertIn("не совет продавать", t)
        self.assertIn("сейчас купить — 7¢, продать — 6¢", t)

    def test_gone_when_source_reversed(self):
        prev = {"q": Q, "yes": True, "cost": 0.05, "src": "venue"}
        c = cand()
        for ev in (evidence([row(0.02)]), evidence(w=whales(300, 900))):
            self.assertTrue(L.why_gone(prev, market(), c,
                                       L.assess(c, ev, None, "venue"))["bad"])

    def test_gone_names_the_source_that_went_silent(self):
        """ФРС 23.12: сигнал держали кошельки, а причиной назвали цену Kalshi."""
        c, v = cand(), row(0.05)
        near = L.assess(c, evidence([v]), opinion(0.05, v, 0.05))
        self.assertIsNotNone(near["pv"])
        for src, a, want in (("whales", near, "кошельков нет"),
                             ("venue", near, "цены сошлись"),
                             ("venue+whales", near, "цены сошлись"),
                             ("whales", L.assess(c, evidence(), None), "кошельков нет"),
                             ("venue", L.assess(c, evidence(), None), "больше не находит")):
            self.assertIn(want, L.why_gone({"src": src}, market(), c, a)["why"], src)

    def test_messages_fit_telegram(self):
        prev = {"q": "Q" * 150, "side": "НЕТ", "cost": 0.05, "url": "https://x/" + "s" * 160}
        g = {"why": "w" * 90, "px": 0.05, "bid": 0.04, "bad": True}
        # Telegram считает 4096 знаков после разбора разметки: адреса ссылок не в счёт
        self.assertLess(len(plain(L.gone_message([(prev, g)] * L.GONE_PER_MSG))), 4096)
        r = {"question": "Q" * 150, "side": "NO", "cost": "0.05", "result": "win"}
        self.assertLess(len(plain(L.results_message([r] * L.GONE_PER_MSG))), 4096)


class Journal(unittest.TestCase):
    def rows(self, n_win, n_lose, src="venue", cost="0.05"):
        return [{"cid": f"{src}{i}", "side": "YES", "strength": "средний", "sources": src,
                 "cost": cost, "mkt": "0.05", "kind": "alert",
                 "result": "win" if i < n_win else "lose"} for i in range(n_win + n_lose)]

    def test_repeats_are_logged_and_gone_price_kept(self):
        rows, c = [], cand()
        a = L.assess(c, evidence([row()]), None)
        self.assertTrue(L.log_add(rows, "alert", c, a, 0))
        self.assertTrue(L.log_add(rows, "alert", c, a, 0))
        self.assertTrue(L.log_add(rows, "digest", c, a, 0))
        self.assertFalse(L.log_add(rows, "digest", c, a, 0))
        L.log_gone(rows, {"cid": "0x1", "yes": True}, {"bid": 0.04, "why": "x"}, 0)
        self.assertEqual([r.get("gone_bid") for r in rows], [None, "0.0400", None])

    def test_old_file_is_readable(self):
        old = L.LOG_COLS[:12]
        with tempfile.TemporaryDirectory() as d, mock.patch.object(L, "LOG", Path(d) / "s.csv"):
            with L.LOG.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, old)
                w.writeheader()
                w.writerow(dict.fromkeys(old, "1"))
            L.log_save(L.log_load())
            back = L.log_load()
        self.assertEqual((back[0]["result"], back[0]["gone_ts"]), ("1", ""))

    def test_resolve(self):
        rows = [{"cid": c, "side": s, "result": ""} for c, s in
                (("a", "YES"), ("a", "NO"), ("b", "YES"), ("c", "YES"))]
        api = mock.Mock()
        api.get.return_value = [
            {"conditionId": "a", "closed": True, "outcomePrices": '["1", "0"]'},
            {"conditionId": "b", "closed": True, "outcomePrices": '["0.5", "0.5"]'},
            {"conditionId": "c", "closed": True, "outcomePrices": '["0.97", "0.03"]'}]
        self.assertEqual(len(L.log_resolve(api, rows)), 3)
        self.assertEqual([r["result"] for r in rows], ["win", "lose", "half", ""])

    def test_scorecard_compares_with_price(self):
        t = plain(L.scorecard(self.rows(3, 37) + self.rows(0, 5, "news")))
        self.assertIn("Kalshi: закрылось 40, выиграло 3 (цена обещала 2.0), итог +$20", t)
        self.assertIn("новости (больше не источник): закрылось 5, выиграло 0", t)
        self.assertIn("Всего +$15, а без трёх лучших ставок −$42", t)
        self.assertIn("не доказательство", t)

    def test_weak_rows_are_not_signals(self):
        weak = [dict(r, strength="слабый") for r in self.rows(3, 3)]
        self.assertIn("ещё не было", L.scorecard(weak))


class Kalshi(unittest.TestCase):
    def ask(self, search, prices, **k):
        def get(url, params=None, timeout=0):
            body = search if "search" in url else prices
            return None if body is None else mock.Mock(json=lambda: body)
        with mock.patch.object(sources, "_get", get):
            return sources.kalshi(Q, "q", **k)

    SEARCH = {"current_page": [{"event_title": TITLE, "series_ticker": "KX", "markets": [
        {"ticker": "T1", "yes_bid_dollars": "0.0200", "yes_ask_dollars": "0.0300"}]}]}

    def exact(self, t="T1", status="active"):
        return {"markets": [{"ticker": t, "yes_bid_dollars": "0.0270",
                             "yes_ask_dollars": "0.0310", "status": status}]}

    def test_exact_price_replaces_rounded(self):
        self.assertAlmostEqual(self.ask(self.SEARCH, self.exact())[0]["prob"], 0.029)
        self.assertAlmostEqual(self.ask(self.SEARCH, None)[0]["prob"], 0.025)
        self.assertEqual(self.ask(self.SEARCH, self.exact(status="settled")), [])

    def test_silence_is_not_absence(self):
        self.assertIsNone(self.ask(None, self.exact()))
        self.assertEqual(self.ask({"current_page": []}, None), [])

    def test_known_market_survives_search(self):
        keep = [row(0.5, ticker="T9")]
        got = self.ask({"current_page": []}, self.exact("T9"), keep=keep)
        self.assertAlmostEqual(got[0]["prob"], 0.029)
        self.assertEqual(self.ask({"current_page": []}, None, keep=keep), [])


class Wallets(unittest.TestCase):
    def stats(self, age_h, pnl, answer):
        """Ответ о кошельке, который бот узнал age_h часов назад с прибылью pnl."""
        api = mock.Mock()
        api.get.side_effect = [answer]
        cache = {"w": {"ts": time.time() - age_h * 3600, "pnl": pnl, "vol": 1e5}}
        return sources.wallet_stats(api, "w", cache), cache, api.get.call_count

    LOSS = {"data": {"pnl": -900.0, "volume": 1e5}}

    def test_profitable_mark_is_rechecked(self):
        """ФРС 23.12: сигнал держался на кошельке, который уже был в убытке."""
        st, cache, n = self.stats(5, 9000.0, self.LOSS)
        self.assertEqual((sources.is_smart(st), cache["w"]["pnl"], n), (False, -900.0, 1))
        self.assertEqual(self.stats(1, 9000.0, self.LOSS)[2], 0)     # проверен недавно
        self.assertEqual(self.stats(100, -5.0, self.LOSS)[2], 0)     # и так не «за»

    def test_silence_does_not_erase_the_mark(self):
        st, cache, _ = self.stats(5, 9000.0, sources.ApiError("503"))
        self.assertTrue(sources.is_smart(st))
        self.assertLess(cache["w"]["ts"], time.time() - 4 * 3600)    # спросим снова


class WholeRun(unittest.TestCase):
    """main() целиком. Каждый вызов run() — один часовой прогон."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        self.markets, self.closed, self.sent = [market()], [], []
        self.ev, self.tg_down, self.asked = evidence([row(0.09)]), False, 0

        def send(_self, text, *a, **k):
            if self.tg_down:
                raise ValueError("нет связи")
            self.sent.append(plain(text))

        def estimate(c, ev):
            self.asked += 1
            vs = ev["venues"]
            return dict(opinion(0.5), venue_index=0 if vs else -1,
                        venue_side_prob=vs[0]["prob"] if vs else -1.0)

        self.api = api = mock.Mock(n_calls=0)
        api.get.side_effect = lambda *a: self.closed
        for target, name, new in (
                (L, "STATE", d / "st.json"), (L, "LOG", d / "s.csv"),
                (L, "Api", lambda **k: api), (L, "AI_PER_DAY", 100),
                (L, "DIGEST_HOUR_UTC", 99),
                (L, "fetch_open", lambda api, cids: ([], set())),
                (L, "gather", lambda *a: dict(self.ev, ts=time.time())),
                (L.pulse, "fetch_markets", lambda api, extra: list(self.markets)),
                (L.judge, "available", lambda: True), (L.judge, "is_free", lambda: True),
                (L.judge, "estimate", estimate), (L.time, "sleep", lambda s: None),
                (L, "Telegram", type("T", (), {"send": send}))):
            p = mock.patch.object(target, name, new)
            p.start()
            self.addCleanup(p.stop)

    def run_bot(self, *args: str) -> list[str]:
        self.sent.clear()
        with mock.patch.object(sys, "argv", ["x", *args]), \
                contextlib.redirect_stdout(io.StringIO()) as buf:
            self.assertEqual(L.main(), 0)
        self.log = buf.getvalue()
        return list(self.sent)

    def age(self, hours: float) -> None:
        """Состарить собранные данные, не трогая счётчик прогонов."""
        st = json.loads(L.STATE.read_text(encoding="utf-8"))
        for v in st["ev"].values():
            v["ts"] -= hours * 3600
        L.STATE.write_text(json.dumps(st), encoding="utf-8")

    def test_signal_life(self):
        self.assertEqual(self.run_bot(), [])                 # первый прогон — ждёт повтора
        got = self.run_bot()
        self.assertEqual(len(got), 1)
        self.assertIn("Средний сигнал", got[0])
        self.assertEqual(self.run_bot(), [])                 # держится — тишина
        self.ev = evidence([row(0.05)])                      # цены сошлись
        self.assertEqual(self.run_bot(), [])
        got = self.run_bot()
        self.assertIn("Новых покупок не делать", got[0])
        self.assertEqual(L.log_load()[0]["gone_bid"], "0.0450")
        self.markets = [market("0x2", "Will something else entirely happen?")]
        self.ev = evidence()
        self.closed = [{"conditionId": "0x1", "closed": True, "outcomePrices": '["1","0"]'}]
        got = self.run_bot()
        self.assertEqual(len(got), 1)
        self.assertIn("Итог: ставка выиграла", got[0])
        self.assertEqual(self.run_bot(), [])                 # итог — один раз
        self.assertEqual(self.asked, 1)                      # ИИ спрошен один раз

    def test_wallet_signal_and_kalshi(self):
        """Путь сигнала ФРС 22–23.12: кошелёк «за», цена на Kalshi ходит рядом."""
        self.markets = [market(clobTokenIds='["yes", "no"]')]
        self.api.book.return_value = {"asks": [{"price": "0.05", "size": "240"}]}
        self.ev = evidence([row(0.05)], whales(900))         # Kalshi не дороже — молчим
        for _ in range(3):
            self.assertEqual(self.run_bot(), [])
        self.assertIn("не шлём: ДА 5.2¢", self.log)
        self.ev = evidence([row(0.062)], whales(900))        # чуть дороже — средний
        self.assertEqual(self.run_bot(), [])
        got = self.run_bot()
        self.assertIn("Средний сигнал", got[0])
        self.assertIn("по 5¢ — на $12", got[0])
        got = self.run_bot("--digest")                       # и в сводке он средний
        self.assertEqual(len(got), 1)
        self.assertIn("Сильных сигналов: 0", got[0])
        self.assertIn("по 5¢ — на $12", got[0])
        self.assertNotIn("· сильный", got[0])
        self.ev = evidence([row(0.09)], whales(900))         # теперь Kalshi «за» всерьёз
        self.assertIn("был средним", self.run_bot()[0])
        self.ev = evidence([row(0.062)], whales(900))        # и держится на мягком пороге
        self.assertEqual(self.run_bot(), [])
        self.assertIn("venue+whales (прислан)", self.log)
        self.ev = evidence([row(0.04)], whales(900))
        self.assertEqual(self.run_bot(), [])
        self.assertIn("не дороже", self.run_bot()[0])

    def test_upgrade_is_announced_when_first_source_is_soft(self):
        """Kalshi держится на мягком пороге, и приходит кошелёк: это «усилился»."""
        self.run_bot()
        self.run_bot()
        self.ev = evidence([row(0.062)])
        self.assertEqual(self.run_bot(), [])
        self.ev = evidence([row(0.062)], whales(900))
        self.assertIn("был средним", self.run_bot()[0])
        self.assertEqual(self.run_bot(), [])

    def test_stale_kalshi_price_does_not_make_a_signal(self):
        """Lutnick 18.12: сигнал ушёл по 9%, хотя Kalshi уже стоил 5.5%."""
        self.run_bot()
        self.age(2.0)                                        # моложе EV_TTL_H
        self.ev = evidence([row(0.055)])
        self.assertEqual(self.run_bot(), [])
        self.assertEqual(self.run_bot(), [])

    def test_old_records_get_a_ticker(self):
        """Запись ИИ, сделанная до 22.12, без тикера: берётся по названию."""
        old = {k: v for k, v in row(0.09).items() if k != "ticker"}
        key = cand()["key"]
        L.STATE.write_text(json.dumps({"ai": {key: opinion(0.05, old, 0.09)}}),
                           encoding="utf-8")
        self.run_bot()
        self.assertEqual(len(self.run_bot()), 1)
        st = json.loads(L.STATE.read_text(encoding="utf-8"))
        self.assertEqual(st["ai"][key]["venue"]["ticker"], "KX-HLUT")
        self.assertEqual(self.asked, 0)

    def test_silent_kalshi_does_not_cancel(self):
        self.run_bot()
        self.run_bot()
        self.ev = evidence(ok=False)
        for _ in range(4):
            self.assertEqual(self.run_bot(), [])
        self.assertIn("источники не ответили", self.log)
        self.ev = evidence([row(0.05)])
        self.run_bot()
        self.assertEqual(len(self.run_bot()), 1)

    def test_undelivered_messages_repeat(self):
        self.run_bot()
        self.tg_down = True
        self.run_bot()
        self.assertEqual(L.log_load(), [])
        self.tg_down = False
        self.assertEqual(len(self.run_bot()), 1)
        self.closed = [{"conditionId": "0x1", "closed": True, "outcomePrices": '["0","1"]'}]
        self.tg_down = True
        self.run_bot()
        self.assertEqual(L.log_load()[0]["result"], "")
        self.tg_down = False
        self.assertIn("ставка проиграла", self.run_bot()[0])

    def test_no_ai_calls_without_reason(self):
        self.ev = evidence()
        self.run_bot()
        self.assertEqual(self.asked, 0)


class Service(unittest.TestCase):
    def test_alarm_not_more_than_twice_a_day(self):
        self.assertTrue(ALARM.due({}, 1e9))
        self.assertFalse(ALARM.due({"alarm_ts": 1e9 - 3600}, 1e9))
        self.assertTrue(ALARM.due({"alarm_ts": 1e9 - 13 * 3600}, 1e9))

    def test_alarm_keeps_bot_state(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "st.json"
            f.write_text('{"sent": {"k": {"ts": 1}}}', encoding="utf-8")
            env = {"TELEGRAM_BOT_TOKEN": "t", "TELEGRAM_CHAT_ID": "c", "RUN_URL": "u"}
            with mock.patch.object(ALARM, "STATE", f), mock.patch.dict("os.environ", env), \
                    mock.patch.object(ALARM, "send", return_value=True) as send, \
                    contextlib.redirect_stdout(io.StringIO()):
                ALARM.main()
                ALARM.main()
            st = json.loads(f.read_text(encoding="utf-8"))
        self.assertEqual(send.call_count, 1)
        self.assertEqual(st["sent"], {"k": {"ts": 1}})

    def test_snapshot_follows_signals(self):
        with tempfile.TemporaryDirectory() as d:
            s, st = Path(d) / "s.csv", Path(d) / "st.json"
            s.write_text("cid,result\na,\nb,win\n", encoding="utf-8")
            st.write_text('{"ev": {"c": {}}}', encoding="utf-8")
            with mock.patch.object(SNAP, "SIGNALS", s), mock.patch.object(SNAP, "LONGSHOTS", st):
                self.assertEqual(SNAP.followed(), {"a", "c"})


if __name__ == "__main__":
    unittest.main()
