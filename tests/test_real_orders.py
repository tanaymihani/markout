"""Checking the fill models against real orders (`markout.lob.real_orders`)."""

from __future__ import annotations

import gzip
from dataclasses import replace

import numpy as np
import pytest
from test_lob_itch import MID, NS, TICK, Feed, random_feed

from markout import results
from markout.lob import itch, lobster
from markout.lob import real_orders as RO
from markout.lob.fills import simulate
from markout.lob.l2 import match_cancels
from markout.lob.lobster import Day, MsgType
from markout.lob.synthetic import random_stream, seeded_exchange

T0 = 36_000.0  # 10:00, inside the session
BID = 999_900  # the best bid of a seeded book


def as_day(messages, book, ticker: str = "TEST", start: float = T0) -> Day:
    """A synthetic stream moved to `start`, so that all of it falls inside the session."""
    return Day(ticker, replace(messages, time=messages.time - messages.time[0] + start), book)


def without_halts(messages, book):
    """The fill simulator ends every order at a trading halt; the synthetic exchange keeps them."""
    on = messages.type != MsgType.HALT
    return tuple(type(x)(*(getattr(x, f)[on] for f in type(x).__dataclass_fields__)) for x in (messages, book))


@pytest.mark.parametrize("seed", range(4))
def test_in_a_strict_queue_a_copy_shares_the_fate_of_the_real_order(seed):
    stream = random_stream(np.random.default_rng(seed), n_events=6000, levels=10, jumps=0.0, better=0.0)
    day = as_day(*without_halts(*stream))
    day.messages.time[:] = T0 + 0.01 * np.arange(len(day))  # no two messages at once (see the next test)
    real = RO.joined_best(day, max_life=np.inf).assign(weight=1.0)
    s = RO.score(day, real, simulate(day.messages, day.book, RO.clones(day, real), "fifo"))
    assert s["traded"] > 100 and s["untraded"] > 100
    assert s["exact"] == s["traded"] and s["missed"] == 0 and s["false"] == 0
    # touch fills orders that never traded, and the size and age rule beats pro rata
    touch = RO.score(day, real, simulate(day.messages, day.book, RO.clones(day, real), "touch"))
    assert touch["false"] > 0
    guess = match_cancels(day.messages, day.book)
    matched = RO.score(day, real, simulate(day.messages, day.book, RO.clones(day, real), "l2", cancels=guess))
    prorata = RO.score(day, real, simulate(day.messages, day.book, RO.clones(day, real), "l2"))
    assert prorata["exact"] < matched["exact"] <= s["exact"]


def test_a_copy_does_not_outlive_the_real_order_within_a_nanosecond():
    ex = seeded_exchange(levels=5, size=1000)
    front = ex.submit(34_201.0, 1, BID + 100, 100)
    pulled = ex.submit(34_202.0, 1, BID + 100, 100)
    ex.delete(34_203.0, front)
    ex.delete(34_204.0, pulled)
    ex.submit(34_204.0, 1, BID + 100, 100)
    ex.market(34_204.0, -1, 100)  # the same instant, after the pull
    day = as_day(*ex.build())
    real = RO.joined_best(day)
    real = real[day.messages.order_id[real["idx"]] == pulled]
    assert len(real) == 1 and real["executed"].item() == 0
    for model in ("touch", "fifo", "l2"):
        assert simulate(day.messages, day.book, RO.clones(day, real), model).filled_qty.tolist() == [0], model


def test_joined_best_keeps_only_orders_that_can_be_tested():
    ex = seeded_exchange(levels=5, size=1000)
    pulled = ex.submit(34_201.0, 1, BID, 100)
    traded = ex.submit(34_202.0, 1, BID, 200)
    partly = ex.submit(34_203.0, 1, BID, 300)  # loses a part before it goes: no single size
    slow = ex.submit(34_204.0, 1, BID, 400)
    better = ex.submit(34_205.0, 1, BID + 100, 100)  # starts a new line
    deep = ex.submit(34_206.0, 1, BID - 100, 100)  # behind the best quote
    second = ex.submit(34_207.0, 1, BID + 100, 700)  # joins that new line
    ex.delete(34_210.0, better)
    ex.delete(34_211.0, deep)
    ex.delete(34_212.0, pulled)
    ex.cancel(34_213.0, partly, 50)
    ex.delete(34_214.0, partly)
    ex.market(34_215.0, -1, 700 + 1000 + 150)  # `second`, the 1000 of the seeded book, 150 of `traded`
    ex.delete(34_216.0, traded)
    ex.delete(34_290.0, slow)
    day = as_day(*ex.build())
    real = RO.joined_best(day)
    assert day.messages.order_id[real["idx"]].tolist() == [pulled, traded, second]
    assert real["size"].tolist() == [100, 200, 700] and real["executed"].tolist() == [0, 150, 700]
    assert real["life"].round(6).tolist() == [11.0, 14.0, 8.0]
    assert day.messages.order_id[RO.joined_best(day, np.inf)["idx"]].tolist() == [pulled, traded, slow, second]


def test_a_trade_at_a_better_price_than_shown_reaches_nobody_in_the_line():
    ex = seeded_exchange(levels=5, size=1000)
    first = ex.submit(34_201.0, 1, BID + 100, 100)
    ranked_higher = ex.submit(34_202.0, 1, BID + 100, 100)  # joins `first`, but trades a tick higher
    ex.improve(34_203.0, ranked_higher, 100, BID + 200)
    ex.delete(34_204.0, first)
    day = as_day(*ex.build())
    real = RO.joined_best(day).assign(weight=1.0)
    assert real["executed"].tolist() == [100] and real["better"].tolist() == [True]
    copies = RO.clones(day, real)
    for model in ("touch", "fifo", "l2"):
        assert simulate(day.messages, day.book, copies, model).filled_qty.tolist() == [0], model
    why = RO.missed_because(day, real, simulate(day.messages, day.book, copies, "fifo"))
    assert why == {"better": 1.0, "out_of_view": 0.0, "other": 0.0, "traded_better": 1.0}
    q = RO.queue_order(day, every=1)
    assert (q["executions"], q["improved"], q["cancel_weight"]["all"]) == (0, 1, 0)  # nobody left behind `first`


def test_every_order_that_joined_is_tested_or_left_out_for_a_reason():
    day = as_day(*random_stream(np.random.default_rng(2), n_events=8000, levels=10))
    everyone, tested = RO.session_orders(day), RO.joined_best(day)
    parts = RO.coverage(everyone)
    assert sum(n for n, _ in parts.values()) == len(everyone)
    assert sum(traded for _, traded in parts.values()) == (everyone["executed"] > 0).sum()
    assert parts["tested"] == [len(tested), (tested["executed"] > 0).sum()]
    assert all(n > 0 for n, _ in parts.values())


def test_sample_weights_restore_the_full_mix():
    day = as_day(*random_stream(np.random.default_rng(1), n_events=6000, levels=10))
    real = RO.joined_best(day)
    s = RO.draw_sample(real, k=40)
    assert len(s) == 80
    traded = s["executed"] > 0
    assert s.loc[traded, "weight"].sum() == pytest.approx((real["executed"] > 0).sum())
    assert s["weight"].sum() == pytest.approx(len(real))


def test_queue_order_tells_a_sweep_from_a_jump_and_places_cancels():
    ex = seeded_exchange(levels=5, size=1000)
    a, b, c, d = (ex.submit(34_201.0 + k, 1, BID + 100, q) for k, q in enumerate((100, 200, 300, 400)))
    ex.execute(34_210.0, b, 50)  # a is still there afterwards: b had a priority nobody could see
    ex.delete(34_211.0, c)  # 100 + 150 of the other 650 shares stood in front of it
    ex.execute(34_212.0, b, 150)  # one order takes a and b, printed out of order
    ex.execute(34_212.0, a, 100)
    ex.execute(34_213.0, d, 400)  # in turn
    q = RO.queue_order(as_day(*ex.build()), every=1)
    assert (q["executions"], q["jump"], q["sweep"], q["unknown"]) == (4, 1, 1, 0)
    assert q["cancel_weight"] == {"all": 300, "known_only": 300}
    assert q["cancel_in_front"]["all"] / 300 == pytest.approx(250 / 650)
    first = RO.GRID[np.array(q["cancel_at_most"]["all"]) > 0][0]
    assert first == pytest.approx(0.4)  # the first grid point at or after 250 / 650


def test_queue_order_forgets_prices_that_leave_the_book():
    """An order whose price drops out of view may be pulled unseen, so it must not count as waiting."""
    ex = seeded_exchange(levels=2, depth=2, size=1000)
    old = ex.submit(34_201.0, 1, BID - 100, 100)  # second level
    ex.submit(34_202.0, 1, BID + 100, 100)  # pushes that level out of the two visible ones
    messages, book = ex.build()
    assert book.bid_price[-1].tolist() == [BID + 100, BID]
    ex.orders.pop(old)  # pulled where nobody sees it
    ex.queues[1][BID - 100].remove(old)
    ex.market(34_203.0, -1, 100)  # the level is back in view
    new = ex.submit(34_204.0, 1, BID - 100, 100)
    ex.market(34_205.0, -1, 2000)
    ex.execute(34_206.0, new, 100)
    q = RO.queue_order(as_day(*ex.build()), every=1)
    assert q["sweep"] + q["jump"] == 0


def test_own_price_counts_the_shares_that_did_not_go_past_us():
    """Two sellers. The first stops at our price and leaves us 40 shares, the second trades 30 below it."""
    ex = seeded_exchange(levels=5, size=100)
    behind = ex.submit(34_201.0, 1, BID, 100)
    ex.submit(34_202.0, -1, BID + 700, 100)  # the last message before ours: it joins after it, behind 200 shares
    ex.submit(34_203.0, 1, BID, 40)
    ex.market(34_204.0, -1, 240)
    ex.market(34_205.0, -1, 30)
    day = as_day(*ex.build())
    order = RO.Orders.make([int(np.flatnonzero(day.messages.order_id == behind)[0]) + 1], 1, BID, 100)
    f = simulate(day.messages, day.book, order, "fifo")
    assert f.part_qty.tolist() == [40, 30]
    assert RO.own_price(day, order, f) == pytest.approx(40 / 70)


def test_cancel_rate_by_age():
    real = RO.pd.DataFrame({"life": [0.0015, 0.5, 20.0], "size": [100] * 3, "executed": [0, 100, 0]})
    a = RO.cancel_ages(None, real)
    assert sum(a["pulled"]) == 2 and a["pulled"][0] == 1  # the one that traded was not pulled
    assert sum(a["seconds"]) == pytest.approx((0.0015 - 0.001) + (0.5 - 0.001) + (20.0 - 0.001))


def test_the_study_runs_end_to_end(monkeypatch):
    """Two days of two synthetic stocks through `cell`, the summary, the figures' inputs and the report."""

    def load_day(ticker, day):
        seed = 10 * int(day[-1]) + len(ticker)
        return as_day(*random_stream(np.random.default_rng(seed), n_events=5000, levels=10), ticker, 34_300.0)

    monkeypatch.setattr(lobster, "load_day", load_day)
    monkeypatch.setattr(RO, "TICKERS", ("AB", "ABC"))
    cells = [RO.cell(d, t) for d in ("2020-01-01", "2020-01-02", "2020-01-03") for t in ("AB", "ABC")]
    res = RO.summarize(cells, raw=[])
    assert res["real"]["fifo"]["exact"]["mean"] > res["real"]["touch"]["exact"]["mean"]
    assert res["real"]["known"]["wrong"]["mean"] <= res["real"]["n=1"]["wrong"]["mean"]
    for c in res["real"].values():
        assert c["exact"]["lo"] <= c["exact"]["mean"] <= c["exact"]["hi"]
    assert res["own_price"]["copies"] > 0.99 > res["own_price"]["grid"]
    text = RO.write(res)
    assert "nan" not in text and "Checked against real orders" in text
    assert f"{sum(c['joined'] for c in cells):,} orders joined" in text


@pytest.mark.data
@pytest.mark.skipif("2019-01-30" not in lobster.itch_days(), reason="ITCH day not converted")
def test_one_real_stock_day_has_not_drifted():
    c = RO.cell("2019-01-30", "BKNG")
    saved = results.load("real_orders")
    if saved is None:
        pytest.skip("no saved results")
    before = next(x for x in saved["cells"] if (x["day"], x["ticker"]) == ("2019-01-30", "BKNG"))
    for part in ("joined", "traded", "tested", "models", "blind", "grid", "queue", "cancels"):
        now = results._clean(c[part])
        assert now == before[part], part


# ------------------------------------------------------------------ the check on the raw file
def saved_day(f: Feed, tmp_path, monkeypatch) -> tuple[str, str]:
    """The feed as the raw file of a day and as the converted day, where the study looks for them."""
    (tmp_path / "raw").mkdir()
    src = tmp_path / "raw" / "01302019.NASDAQ_ITCH50.gz"
    src.write_bytes(gzip.compress(bytes(f.out)))
    monkeypatch.setattr(itch, "ITCH_RAW", tmp_path / "raw")
    monkeypatch.setattr(lobster, "ITCH_DIR", tmp_path / "itch")
    itch.convert(src, ["TEST"], out_root=tmp_path / "itch")
    return "2019-01-30", "TEST"


def test_the_raw_feed_and_the_converted_day_count_the_same_trades(tmp_path, monkeypatch):
    c = RO.check_raw(saved_day(random_feed(13, n=12_000), tmp_path, monkeypatch))
    assert c["raw"]["executions"] == c["walk"]["executions"] > 50
    assert c["raw"]["improved"] == c["walk"]["improved"] > 0
    assert c["raw"]["out_of_turn"] == c["walk"]["out_of_turn"] == 0  # this exchange always trades the oldest first


def test_a_trade_out_of_turn_is_counted_and_told_from_an_order_shown_late(tmp_path, monkeypatch):
    f = Feed(np.random.default_rng(0))
    f.directory(NS, 1, "TEST")
    t = int(RO.SESSION[0] * NS)
    for i, ref in enumerate((20, 30, 10, 40)):  # number 10 was shown after 20 and 30, but was entered before them
        f.add(t + 1000 * i, 1, ref, 1, 100, MID)
    f.execute(t + NS, 1, 10, 100)  # overtakes 20: shown late
    f.execute(t + 2 * NS, 1, 40, 50)  # overtakes 20: a younger order
    f.execute(t + 3 * NS, 1, 20, 100)  # in turn
    f.execute(t + 4 * NS, 1, 30, 100, at=MID + TICK)  # a better price than shown: not a trade in this queue
    c = RO.raw_out_of_turn(*saved_day(f, tmp_path, monkeypatch))
    assert c == {"executions": 3, "out_of_turn": 2, "entered_first": 1, "improved": 1}
