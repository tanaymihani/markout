"""A desk's jobs in every stock (cpp/execution.cpp) against a Python version, job by job.

The Python version knows nothing of the C++ one: it hands every resting order to `fills.simulate_python`, one after the
other where an order is moved, looks up the book when a job crosses the spread, and adds up what was paid."""

from __future__ import annotations

from dataclasses import fields, replace

import numpy as np
import pytest
from test_lob_market import MID, NS, T0, feed_of, pieces, quoted

from markout.lob import execution, fills, itch, lobster, market
from markout.lob.execution import Tactic, Work
from markout.lob.fills import ALL_MODELS, Orders, simulate_python
from markout.lob.lobster import DUMMY_ASK, DUMMY_BID, TICK, Book, Messages, MsgType, state_index
from markout.lob.synthetic import random_stream

pytestmark = pytest.mark.skipif(not market.available(), reason="C++ extension not built (make cpp)")

DEEP = 40  # levels, enough to see the whole book of a random stream
NEVER = 1e6  # seconds, long after a day has ended
TACTICS = (
    *(Tactic(), Tactic(wait=2), Tactic(wait=9), Tactic(wait=30)),
    *(Tactic(wait=30, thin=0.2, delay=0), Tactic(wait=30, thin=0.4, delay=0.7), Tactic(wait=9, thin=0.4, delay=0)),
    *(Tactic(wait=9, peg=True), Tactic(wait=30, peg=True), Tactic(wait=30, peg=True, thin=0.4, delay=0.0)),
    *(
        Tactic(wait=30, tight=0.5, delay=0.3),
        Tactic(wait=30, peg=True, tight=0.8, delay=0.0),
        Tactic(9, True, thin=0.1, tight=0.4, delay=0.1),
    ),
    *(
        Tactic(wait=30, peg=True, lag=0.4),
        Tactic(9, True, thin=0.2, delay=0.1, lag=1.7),
        Tactic(wait=30, peg=True, lag=1.7),
    ),
    *(Tactic(wait=w, peg=True, back=False, lag=g) for w, g in ((9, 0.0), (30, 0.0), (30, 0.4), (30, 1.7))),
    Tactic(wait=30, peg=True, back=False, thin=0.4, delay=0.0),
)


def deep_stream(rng: np.random.Generator, n: int) -> tuple[Messages, Book]:
    """A random stream in whole nanoseconds that is halted once, until its next message about trading."""
    m, book = random_stream(rng, n, DEEP, jumps=0.1, better=0.1)
    halt = m.type == MsgType.HALT
    price = np.where(halt, np.where(np.cumsum(halt) == 2, -1, 1), m.price)
    return replace(m, time=np.round(m.time * NS) / NS, price=price), book


def top(book: Book, levels: int) -> Book:
    return Book(*(x[:, :levels].copy() for x in (book.ask_price, book.ask_size, book.bid_price, book.bid_size)))


def sweep(book: Book, i: int, side: int, shares: int) -> float:
    """What `shares` cost when they cross the spread, all together, with the book as it stood after message i."""
    price, size = (book.ask_price, book.ask_size) if side > 0 else (book.bid_price, book.bid_size)
    levels = [(p, q) for p, q in zip(price[i].tolist(), size[i].tolist()) if q > 0]
    if shares and not levels:
        return np.nan
    paid = 0.0
    for k, (p, q) in enumerate(levels):
        n = shares if k + 1 == len(levels) else min(shares, q)
        paid, shares = paid + n * p, shares - n
    return paid


def rest(m: Messages, book: Book, i: int, side: int, price: int, shares: int, until: float, model: str) -> list:
    """(message, shares, price) of every fill of an order placed after message i."""
    order = Orders.make([i], side, price, shares, until - m.time[i] + 1e-7)
    f = simulate_python(m, book, order, model)
    return [(k, q, price) for q, k in zip(f.part_qty.tolist(), f.part_idx.tolist()) if m.time[k] <= until]


def order(
    m: Messages, book: Book, seen: Book, at: float, side: int, work: Work, t: Tactic, until: float, model: str
) -> list:
    """(message, shares, price) of every fill of the one order a job has in the market, wherever it moves.

    `sent` is the order on its way: its price, or None for an order the exchange prices when it arrives, and when that is."""
    own, far = (book.bid_price, book.ask_price) if side > 0 else (book.ask_price, book.bid_price)
    own, far, lag = own[:, 0], far[:, 0], t.lag if t.peg else work.latency
    can_rest = (book.bid_size[:, 0] > 0) & ((book.ask_size[:, 0] == 0) | (book.bid_price[:, 0] < book.ask_price[:, 0]))
    if side < 0:
        clear = (book.bid_size[:, 0] == 0) | (book.bid_price[:, 0] < book.ask_price[:, 0])
        can_rest = (book.ask_size[:, 0] > 0) & clear
    i, price, left, fills = int(state_index(m.time, at)), None, work.shares, []
    sent = (None if t.peg and lag == 0 else int(own[i]), at + work.latency)
    while left > 0:
        if sent is None:  # the next moment at which the order is not where the tactic wants it
            off = np.full(len(m), price is None) | (t.peg & (side * own > side * (price or 0)))
            off |= t.peg & t.back & (side * own < side * (price or 0))
            off &= can_rest & settled(m) & (np.arange(len(m)) > i) & (m.time <= until)
            sent = (int(own[off][0]), m.time[off][0] + lag) if off.any() else (None, NEVER)
        k = int(state_index(m.time, round(sent[1] * NS) / NS))  # it arrives after this message
        if price is not None:  # until then, the old one is in the market
            new = [x for x in rest(m, book if t.peg else seen, i, side, price, left, until, model) if x[0] <= k]
            fills, left = fills + new, left - sum(q for _, q, _ in new)
        if sent[1] > until:
            break
        price = sent[0] if sent[0] is not None else int(own[k]) if can_rest[k] else None
        there = book.ask_size[k, 0] if side > 0 else book.bid_size[k, 0]
        if price is not None and there and side * price >= side * far[k]:
            price = None  # it would trade at once: refused
        i, now, sent = k, sent[1], None
        if can_rest[k] and (price is None or t.peg and (side * own[k] > side * price or t.back and own[k] != price)):
            sent = (int(own[k]), now + lag)
    return fills


def settled(m: Messages) -> np.ndarray:
    """After which messages the book can be judged: the last one of each moment. One incoming order can be many of them."""
    return np.append(m.time[1:] != m.time[:-1], True)


def reference(m: Messages, book: Book, work: Work) -> dict:
    """Every job: start, side and, for every tactic and model, the cost a share and the share that was filled resting."""
    seen, out = top(book, work.levels), {"start": [], "side": [], "cost": [], "got": []}
    halts, spreads, skipped = m.time[m.type == MsgType.HALT], [], 0
    codes = [(h, p != 1) for h, p in zip(halts.tolist(), m.price[m.type == MsgType.HALT].tolist())]
    for at in np.arange(int((work.last - work.first) / work.every) + 1) * work.every + work.first:
        i = int(state_index(m.time, at))
        bid, ask = int(book.bid_price[i, 0]), int(book.ask_price[i, 0])
        halted = next((stopped for h, stopped in reversed(codes) if h <= at), False)
        skipped += halted
        if halted or bid == DUMMY_BID or ask == DUMMY_ASK or bid >= ask:
            continue
        spreads.append(ask - bid)
        for side in (1, -1):
            far, near = (book.ask_size, book.bid_size) if side > 0 else (book.bid_size, book.ask_size)
            whole = (book.ask_size[:, 0] > 0) & (book.bid_size[:, 0] > 0) & settled(m)
            thickness = np.where(whole, far[:, 0] / np.maximum(far[:, 0] + near[:, 0], 1), 1.0)
            width = np.where(whole, (book.ask_price[:, 0] - book.bid_price[:, 0]) / np.mean(spreads), np.inf)
            mid = (bid + ask) / 2
            cost, got = np.zeros((2, len(work.tactics), len(ALL_MODELS)))
            stops = []
            for a, t in enumerate(work.tactics):
                stop = at + max(t.wait, work.latency)
                for signal in (thickness < t.thin, width <= t.tight + 1e-12):
                    k = i + int(np.argmax(signal[i:]))
                    if signal[k]:
                        stop = min(stop, max(m.time[k], at) + t.delay)
                stop = round(stop * NS) / NS
                stops.append(stop)
                for b, model in enumerate(ALL_MODELS):
                    fills = order(m, book, seen, at, side, work, t, stop, model) if t.wait > 0 else []
                    filled, paid = sum(q for _, q, _ in fills), float(sum(q * p for _, q, p in fills))
                    paid += sweep(book, int(state_index(m.time, stop)), side, work.shares - filled)
                    cost[a, b], got[a, b] = side * (paid / work.shares - mid), filled / work.shares
            if np.isnan(cost).any() or ((halts > at) & (halts <= max(stops))).any():
                continue
            for name, x in (("start", at), ("side", side), ("cost", cost), ("got", got)):
                out[name].append(x)
    return {k: np.array(v) for k, v in out.items()} | {"halted": skipped}


@pytest.mark.parametrize("seed", range(5))
def test_every_job_matches_the_reference(seed):
    levels, latency, rng = 3 + seed, (0.0, 0.005, 0.3, 0.9, 0.3)[seed], np.random.default_rng(500 + seed)
    (m, book), (other, _) = deep_stream(rng, 1800), deep_stream(rng, 700)
    work = Work(34_203.0, m.time[-1] - 40, 7.3, False, shares=250, levels=levels, latency=latency, tactics=TACTICS)
    run = execution.run(pieces(feed_of(m, other), rng), work, trace=["S1"])
    ref = reference(m, book, work)
    by = np.lexsort((-run.done["side"], run.done["start"]))
    assert len(by) == len(ref["start"]) > 80 and run.stocks["spoiled"][0] > 0
    assert run.stocks["halted"][0] == ref["halted"] and (ref["halted"] > 0 or seed != 0)
    assert np.allclose(run.done["start"][by], ref["start"], rtol=0, atol=1e-9)
    assert np.array_equal(run.done["side"][by], ref["side"])
    for k, t in enumerate(TACTICS):
        assert np.allclose(run.done["got"][by][:, k], ref["got"][:, k], rtol=0, atol=1e-12), str(t)
        assert np.allclose(run.done["cost"][by][:, k], ref["cost"][:, k], rtol=0, atol=1e-6), str(t)

    # the sums are the sums of the jobs, split by how much of the best quotes stood on the far side
    done, first = run.done, run.stocks.index[run.stocks["symbol"] == "S1"][0]
    fifth = np.minimum(
        (done["far"] / (done["near"] + done["far"]) * execution.FIFTHS).astype(int), execution.FIFTHS - 1
    )
    for k in range(execution.FIFTHS):
        mine = fifth == k
        assert run.jobs[first, k] == mine.sum() > 0
        assert np.allclose(run.cost[first, k], (done["cost"][mine] / done["mid"][mine, None, None]).sum(axis=0))
        assert np.allclose(run.got[first, k], (done["got"][mine] / done["mid"][mine, None, None]).sum(axis=0))
    # the streams use everything: fills in part, early crossings, moved orders, orders moved late
    got, cost = ref["got"][:, :, 1], ref["cost"][:, :, 1]
    assert ((got > 0) & (got < 1)).any(axis=0).sum() > len(TACTICS) - 5  # an order that chases is mostly filled whole
    for a, b in ((4, 3), (8, 3), (9, 8), (10, 3), (11, 8), (13, 8), (15, 13), (17, 8), (18, 13), (19, 15), (20, 9)):
        assert (cost[:, a] != cost[:, b]).mean() > 0.02, (str(TACTICS[a]), str(TACTICS[b]))


def on_a_window(m: Messages, book: Book, orders: Orders, model: str):
    """`fills.simulate` on the messages one order can see, which gives the same fills as the whole day and is much faster."""
    i, end = (
        orders.place_idx[0],
        np.searchsorted(m.time, m.time[orders.place_idx[0]] + orders.max_wait[0], side="right"),
    )
    m, book = (type(x)(*(getattr(x, f.name)[i : end + 2] for f in fields(x))) for x in (m, book))
    f = fills.simulate(m, book, replace(orders, place_idx=np.zeros(1, dtype=np.int64)), model)
    return replace(f, part_idx=f.part_idx + i)


@pytest.mark.data
@pytest.mark.slow
@pytest.mark.skipif("2019-12-30" not in lobster.itch_days(), reason="ITCH day not converted")
def test_a_real_stock_day_matches_the_reference(monkeypatch):
    """SIRI, an order each way every ten minutes: C++ on the raw feed of the exchange, Python on the converted files.

    Report 12 says how INTC, CSCO, NFLX and AMZN came out the same way."""
    raw = itch.ITCH_RAW / "12302019.NASDAQ_ITCH50.gz"
    if not raw.exists():
        pytest.skip("raw ITCH day not downloaded")
    chase = Tactic(wait=60, peg=True, back=False, lag=0.005)
    ways = (Tactic(), Tactic(wait=300), Tactic(wait=300, peg=True), chase, replace(chase, thin=0.2))
    work = Work(every=600.0, staggered=False, levels=10, tactics=ways)
    done = execution.run(itch.feed(raw), work, only=["SIRI"], trace=["SIRI"]).done
    day = lobster.load_day("SIRI", "2019-12-30")
    monkeypatch.setitem(globals(), "simulate_python", on_a_window)
    ref = reference(replace(day.messages, time=np.round(day.messages.time * NS) / NS), day.book, work)
    by = np.lexsort((-done["side"], done["start"]))
    assert np.array_equal(done["start"][by], ref["start"]) and len(by) == 74
    assert np.allclose(done["cost"][by], ref["cost"], rtol=0, atol=1e-6)
    assert (
        np.allclose(done["got"][by], ref["got"], rtol=0, atol=1e-12) and (ref["got"][:, 1:].mean(axis=(0, 2)) > 0).all()
    )


# ------------------------------------------------------------------ small feeds with known answers
def one(feed, *tactics: Tactic, **kw) -> dict:
    """The cost in ticks and the filled share of the first job to buy, by tactic and model."""
    work = Work(**{"first": T0, "last": T0, "staggered": False, "tactics": tactics, **kw})
    done = execution.run([feed.bytes()], work, trace=["S1"]).done
    k = int(np.argmax(done["side"] > 0))
    return {"cost": done["cost"][k] / TICK, "got": done["got"][k], "jobs": len(done["side"])}


def test_crossing_costs_half_the_spread_and_walks_the_book():
    x = one(quoted(), Tactic())
    assert x["jobs"] == 2 and x["cost"].tolist() == [[0.5] * 4] and not x["got"].any()
    f = quoted().add(30_001, 3, -1, 500, MID + 2 * TICK)
    assert one(f, Tactic(), shares=400)["cost"][0, 0] == pytest.approx((300 * 0.5 + 100 * 1.5) / 400)


def test_a_patient_order_earns_half_the_spread_if_its_turn_comes():
    f = quoted().put(T0 + 1, b"E", "QIQ", 1, 300, 0).add(T0 + 2, 3, 1, 500, MID).put(T0 + 3, b"E", "QIQ", 3, 40, 0)
    x = one(f, Tactic(wait=60), Tactic(wait=2.5))
    assert x["got"][0].tolist() == [1.0, 0.4, 0.0, 0.4]  # touch, queue, trade-through, L2
    assert x["cost"][0] == pytest.approx([-0.5, 0.4 * -0.5 + 0.6 * 0.5, 0.5, 0.4 * -0.5 + 0.6 * 0.5])
    assert x["got"][1].tolist() == [1.0, 0.0, 0.0, 0.0]  # too early for the queue


def test_the_order_crosses_when_the_far_side_thins_out():
    f = quoted().put(T0 + 1, b"X", "QI", 2, 280).put(T0 + 2, b"D", "Q", 2).add(T0 + 2, 5, -1, 100, MID + 3 * TICK)
    x = one(f, Tactic(wait=60, thin=0.1, delay=0.5), Tactic(wait=60, thin=0.1, delay=2), Tactic(wait=60), shares=20)
    assert x["cost"][:, 1].tolist() == [0.5, 2.5, 2.5]  # in time at the old price; too late; never saw it coming


def test_the_order_crosses_when_the_spread_is_tight():
    f = quoted().put(T0 - 1, b"D", "Q", 2).add(T0 - 1, 3, -1, 300, MID + 6 * TICK)  # six ticks wide
    f.add(T0 + 1, 4, -1, 300, MID + 4 * TICK).add(T0 + 2, 5, -1, 300, MID + 2 * TICK).put(T0 + 3, b"D", "Q", 5)
    x = one(f, *(Tactic(wait=60, tight=k, delay=0.5) for k in (0.0, 0.2, 0.5, 0.7, 1.0)))
    assert x["cost"][:, 1].tolist() == [
        1.0,
        1.0,
        -1.0,
        1.0,
        3.0,
    ]  # the price paid less the mid at the start, 3 ticks up


def test_an_order_that_is_replaced_never_looked_gone():
    f = quoted().add(30_001, 3, -1, 10, MID + 5 * TICK)  # ten shares behind the ask: thin, if the ask were gone
    f.put(T0 + 1, b"U", "QQII", 2, 4, 200, MID + TICK).put(T0 + 2, b"D", "Q", 4)
    x = one(f, Tactic(wait=60, thin=0.1, delay=0.5), Tactic(wait=60), shares=10)
    assert x["cost"][:, 1].tolist() == [4.5, 4.5]  # and not 0.5, at the ask that was there all along
    f = quoted().put(T0 - 1, b"D", "Q", 1).add(T0 - 1, 3, 1, 300, MID - 5 * TICK).add(T0 - 1, 4, 1, 300, MID - TICK)
    f.put(T0 + 1, b"U", "QQII", 4, 5, 300, MID).put(T0 + 2, b"X", "QI", 2, 299)  # the bid is a tick higher now
    x = one(f, Tactic(wait=60, tight=0.5, delay=0.5), shares=10)
    assert x["cost"][:, 1].tolist() == [1.0]


def test_a_large_order_is_judged_when_all_of_it_is_in():
    f = quoted().add(30_001, 3, -1, 10, MID + 2 * TICK).add(30_001, 4, -1, 900, MID + 3 * TICK)
    f.put(T0 + 1, b"E", "QIQ", 2, 300, 0).put(T0 + 1, b"E", "QIQ", 3, 10, 0)  # through two prices at once
    f.add(T0 + 2, 5, -1, 300, MID + TICK)
    x = one(f, Tactic(wait=60, thin=0.1, delay=0.5), Tactic(wait=60))
    assert x["cost"][:, 1].tolist() == [0.5, 0.5]  # the ten shares were never the best offer for anyone to see


def test_a_moved_order_joins_the_better_price_at_the_back():
    f = quoted().add(T0 + 1, 3, -1, 300, MID + 3 * TICK).put(T0 + 1.5, b"D", "Q", 2).add(T0 + 2, 4, 1, 60, MID + TICK)
    f.add(T0 + 3, 5, 1, 200, MID + TICK).put(T0 + 4, b"E", "QIQ", 4, 60, 0).put(T0 + 5, b"E", "QIQ", 5, 100, 0)
    x = one(f, Tactic(wait=60, peg=True), Tactic(wait=60))
    assert x["got"][:, 1].tolist() == [1.0, 0.0]
    assert x["cost"][:, 1].tolist() == [0.5, 2.5]  # a tick more than at first; left behind, it pays the new ask
    late = one(
        f, *(Tactic(wait=60, peg=True, lag=k) for k in (0.5, 1.5, 59.0))
    )  # in line before the 200, behind them, too late
    assert late["got"][:, 1].tolist() == [1.0, 0.0, 0.0] and late["cost"][:, 1].tolist() == [0.5, 2.5, 2.5]


def test_an_order_far_from_the_best_price_keeps_its_place():
    f = quoted().add(T0 + 1, 3, -1, 300, MID + 30 * TICK).put(T0 + 1, b"D", "Q", 2)
    for k in range(1, 13):  # twelve better prices come and go
        f.add(T0 + 2, 10 + k, 1, 100, MID + k * TICK)
    for k in range(1, 13):
        f.put(T0 + 3, b"D", "Q", 10 + k)
    f.put(T0 + 4, b"E", "QIQ", 1, 300, 0).add(T0 + 5, 30, 1, 500, MID).put(T0 + 6, b"E", "QIQ", 30, 100, 0)
    assert one(f, Tactic(wait=60))["got"][0, 1] == 1.0
    assert one(f, Tactic(wait=60), levels=10)["got"][0, 1] == 0.0  # what ten levels show, as in LOBSTER's files


def chase(**kw) -> Tactic:
    return Tactic(peg=True, back=False, **kw)


def test_a_pegged_order_also_goes_back_and_a_chasing_one_stays_alone():
    f = quoted().add(30_001, 3, 1, 200, MID - 2 * TICK).put(T0 + 1, b"D", "Q", 1)  # everybody else leaves the bid
    f.add(T0 + 2, 4, -1, 50, MID)  # a seller who takes what is there: the order that stayed
    x = one(f, Tactic(wait=60, peg=True), chase(wait=60), Tactic(wait=60), shares=50)
    assert x["got"][:, 1].tolist() == [0.0, 1.0, 1.0] and x["cost"][:, 1].tolist() == [-0.5, -0.5, -0.5]
    f.put(T0 + 3, b"E", "QIQ", 3, 200, 0).add(T0 + 4, 5, 1, 100, MID - 2 * TICK).put(T0 + 5, b"E", "QIQ", 5, 50, 0)
    x = one(f, Tactic(wait=60, peg=True), chase(wait=60), shares=50)  # behind the 200, before the 100
    assert x["got"][:, 1].tolist() == [1.0, 1.0] and x["cost"][:, 1].tolist() == [-2.5, -0.5]


def test_an_order_the_desk_moves_goes_to_the_price_the_desk_saw():
    f = quoted().add(T0 + 1, 3, -1, 300, MID + 3 * TICK).put(T0 + 1.5, b"D", "Q", 2).add(T0 + 2, 4, 1, 60, MID + TICK)
    f.put(T0 + 2.2, b"D", "Q", 4).add(T0 + 2.8, 5, -1, 100, MID + TICK)  # the better bid is gone when the order arrives
    x = one(f, Tactic(wait=60, peg=True, lag=0.5), chase(wait=60, lag=0.5), chase(wait=60, lag=1.5), chase(wait=60))
    assert x["got"][:, 1].tolist() == [1.0, 1.0, 0.0, 1.0]  # alone at a price nobody else wants, until a seller comes
    assert x["cost"][:, 1].tolist() == [0.5, 0.5, 0.5, 0.5]  # the third came too late and took the new ask at the end


def test_an_order_that_would_trade_on_arrival_is_refused_and_sent_again():
    f = quoted().add(T0 + 1, 3, -1, 300, MID + 3 * TICK).put(T0 + 1.5, b"D", "Q", 2).add(T0 + 2, 4, 1, 60, MID + TICK)
    f.put(T0 + 2.2, b"D", "Q", 4).add(T0 + 2.4, 5, -1, 40, MID + TICK)  # the ask is where the order wants to go
    f.put(T0 + 2.8, b"E", "QIQ", 1, 300, 0).add(T0 + 4, 6, 1, 100, MID).put(T0 + 5, b"E", "QIQ", 6, 100, 0)
    f.put(T0 + 6, b"D", "Q", 5)
    x = one(f, Tactic(wait=60, peg=True, lag=0.5), Tactic(wait=60, peg=True, lag=0.7), Tactic(wait=60), shares=40)
    # refused at T0 + 2.5 and sent again for the bid at MID, which has traded by T0 + 3: it stands there alone and is first in line.
    # The slower one is refused at 2.7, asks for MID as well, arrives at 3.4 and waits in the same place
    assert x["got"][:, 1].tolist() == [1.0, 1.0, 1.0] and x["cost"][:, 1].tolist() == [-0.5, -0.5, -0.5]


def test_the_first_order_takes_time_too():
    f = quoted().add(T0 + 0.2, 3, 1, 100, MID).put(T0 + 1, b"E", "QIQ", 1, 300, 0).put(T0 + 2, b"E", "QIQ", 3, 50, 0)
    f.add(T0 + 2.5, 4, 1, 300, MID)
    early, late = (one(f, Tactic(wait=60), Tactic(), latency=x, shares=50) for x in (0.1, 0.3))
    assert early["got"][:, 1].tolist() == [1.0, 0.0] and late["got"][:, 1].tolist() == [0.0, 0.0]  # behind the 100
    f = quoted().put(T0 + 0.2, b"D", "Q", 2).add(T0 + 0.2, 3, -1, 300, MID + 2 * TICK)
    assert one(f, Tactic(), latency=0.1)["cost"][0, 1] == 0.5 and one(f, Tactic(), latency=0.3)["cost"][0, 1] == 1.5


def test_no_job_starts_in_a_halt():
    f = quoted().put(T0 - 1, b"H", "8scc4s", b"S1", b"H", b" ", b"")
    work = Work(first=T0, last=T0 + 20, every=10, staggered=False, tactics=(Tactic(),))
    run = execution.run([f.put(T0 + 5, b"H", "8scc4s", b"S1", b"T", b" ", b"").bytes()], work)
    assert run.stocks["halted"].tolist() == [1]
    assert run.jobs.sum() == 4  # at T0 + 10 and T0 + 20, one to buy and one to sell


def test_every_stock_has_its_own_moment():
    f = quoted()
    a = execution.run([f.bytes()], Work(first=T0, last=T0 + 600, every=60), trace=["S1"]).done["start"]
    b = execution.run([f.bytes()], Work(first=T0, last=T0 + 600, every=60, staggered=False), trace=["S1"]).done["start"]
    assert np.allclose(np.unique(b), T0 + 60 * np.arange(11)) and 0 < a.min() - T0 < 60
    assert np.allclose(np.diff(np.unique(a)), 60) and a.max() <= T0 + 600


def test_a_desk_can_keep_to_some_stocks():
    rng = np.random.default_rng(1)
    (m, _), (other, _) = deep_stream(rng, 300), deep_stream(rng, 300)
    run = execution.run([feed_of(m, other)], Work(34_203.0, m.time[-1], 5.0, tactics=TACTICS), only=["S2"])
    assert run.stocks["symbol"].tolist() == ["S2"] and run.jobs.shape == (1, 5) and run.jobs.sum() > 0
    everyone = execution.run([feed_of(m, other)], Work(34_203.0, m.time[-1], 5.0, tactics=TACTICS))
    assert np.array_equal(everyone.cost[1], run.cost[0])


def test_work_that_makes_no_sense_is_refused():
    numbers = ({"every": 0}, {"shares": 0}, {"levels": 0}, {"latency": -1})
    for bad in (*numbers, {"tactics": ()}, {"tactics": (Tactic(-1),)}):
        with pytest.raises(ValueError, match="need|no tactics"):
            execution.run([], Work(**bad))


def test_the_names_say_what_a_tactic_does():
    names = [
        str(t)
        for t in (
            *(Tactic(), Tactic(wait=60), Tactic(60, peg=True), chase(wait=60)),
            *(Tactic(60, thin=0.3), Tactic(60, lag=0.005)),
            *(Tactic(60, peg=True, tight=0.5, delay=0.05), chase(wait=60, thin=0.2, lag=0.005)),
        )
    ]
    assert names == [
        *("cross", "post 60", "peg 60", "chase 60", "post 60 thin 0.3", "post 60"),
        *("peg 60 tight 0.5 after 50 ms", "chase 60 lag 5 ms thin 0.2"),
    ]
