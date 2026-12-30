"""Orders in every stock at once (cpp/market.cpp) against the Python reference, order by order.

Random streams of the test exchange are written as ITCH bytes, mixed with a second stock's messages,
and go through the feed handler in random pieces. The reference sees the same events as a LOBSTER day
and runs `simulate_python`. Every order must get the same fills at the same times with the same gains,
under all four models."""

from __future__ import annotations

import struct

import numpy as np
import pandas as pd
import pytest

from markout.lob import market
from markout.lob.fills import ALL_MODELS, End
from markout.lob.lobster import TICK, Day, Messages, MsgType
from markout.lob.markouts import HORIZONS, order_markouts, sample_orders, summarize_markouts
from markout.lob.synthetic import random_stream

pytestmark = pytest.mark.skipif(not market.available(), reason="C++ extension not built (make cpp)")

NS = 10**9
STATE = {-1: b"H", 0: b"P", 1: b"T"}


def as_itch(m: Messages, locate: int, first_ref: int = 0) -> list[tuple[int, bytes]]:
    """A stream of the test exchange as ITCH messages: (nanoseconds, body)."""
    out: list[tuple[int, bytes]] = []
    symbol, done = b"%-8d" % locate, -1

    def put(kind: bytes, layout: str, *values) -> None:
        head = struct.pack(">cHHHI", kind, locate, 0, t >> 32, t & 0xFFFFFFFF)
        out.append((t, head + struct.pack(">" + layout, *values)))

    for n in range(len(m)):
        t, kind, d = round(m.time[n] * NS), m.type[n], int(m.direction[n])
        ref, size, price = int(m.order_id[n]) + first_ref, int(m.size[n]), int(m.price[n])
        side = b"B" if d > 0 else b"S"
        then = n + 1 < len(m) and (m.time[n + 1], m.type[n + 1], m.direction[n + 1]) == (m.time[n], MsgType.SUBMIT, d)
        if n == done:  # already told by the message before
            continue
        if kind == MsgType.SUBMIT:
            put(b"A", "QcI8sI", ref, side, size, symbol, price)
        elif kind in (MsgType.CANCEL, MsgType.DELETE) and m.improved[n]:  # a better price, printed by someone else
            put(b"C", "QIQcI", ref, size, 0, b"N", price + d * TICK)
        elif kind == MsgType.CANCEL:
            put(b"X", "QI", ref, size)
        elif kind == MsgType.DELETE and then:  # one message for the order that leaves and the one in its place
            put(b"U", "QQII", ref, int(m.order_id[n + 1]) + first_ref, int(m.size[n + 1]), int(m.price[n + 1]))
            done = n + 1
        elif kind == MsgType.DELETE:
            put(b"D", "Q", ref)
        elif kind == MsgType.EXECUTE:
            put(b"E", "QIQ", ref, size, 0)
        elif kind == MsgType.HIDDEN and m.order_id[n]:  # one message for the trade and the shares that leave
            put(b"C", "QIQcI", ref, size, 0, b"Y", price)
            done = n + 1
        elif kind == MsgType.HIDDEN:
            put(b"P", "QcI8sIQ", 0, side, size, symbol, price, 0)
        elif kind == MsgType.CROSS:
            put(b"Q", "Q8sIQc", size, symbol, price, 0, b"O")
        else:
            put(b"H", "8scc4s", symbol, STATE[price], b" ", b"")
    return out


def directory(locate: int, symbol: bytes) -> bytes:
    head = struct.pack(">cHHHI", b"R", locate, 0, 0, 1)
    return head + symbol.ljust(8) + b"QN" + struct.pack(">I", 100) + b"NC  PNN1N" + struct.pack(">I", 0) + b"N"


def feed_of(*streams: Messages) -> bytes:
    """One feed with the streams as stocks S1, S2, ... in the order of their clocks."""
    bodies = [directory(k, b"S%d" % k) for k in range(1, len(streams) + 1)]
    mixed = [x for k, m in enumerate(streams, 1) for x in as_itch(m, k, k * 10**9)]
    bodies += [body for _, body in sorted(mixed, key=lambda x: x[0])]
    return b"".join(struct.pack(">H", len(b)) + b for b in bodies)


def pieces(data: bytes, rng: np.random.Generator, most: int = 3000):
    i = 0
    while i < len(data):
        j = i + int(rng.integers(1, most))
        yield data[i:j]
        i = j


def stream(rng: np.random.Generator, n: int, levels: int, **kw) -> Day:
    """A random stream whose times are whole nanoseconds, as a feed has them."""
    m, book = random_stream(rng, n, levels, **kw)
    ns = np.round(m.time * NS) / NS
    return Day("S1", Messages(ns, m.type, m.order_id, m.size, m.price, m.direction, m.improved), book)


def reference(day: Day, plan: market.Plan) -> pd.DataFrame:
    """The same orders through the Python engine. A moment without a bid or an ask has no order in the whole-market run."""
    session = (plan.first, plan.last + plan.wait + max(HORIZONS))
    sample = sample_orders(day, plan.every, plan.wait, plan.shares, session=session)
    df = order_markouts(day, sample, models=ALL_MODELS, engine="python")
    i, buy = sample.orders.place_idx[df["order"]], df["side"] > 0
    ours, theirs = (np.where(x, day.book.bid_size[i, 0], day.book.ask_size[i, 0]) for x in (buy, ~buy))
    df["lean"] = np.select([ours >= 2 * theirs, theirs >= 2 * ours], ["with", "against"], "even")
    return df[df["mid0"].notna()].sort_values(["decision_time", "side"], kind="stable")


@pytest.mark.parametrize("seed", range(8))
def test_every_order_matches_the_reference(seed):
    levels, rng = 2 + seed, np.random.default_rng(1000 + seed)
    day, other = stream(rng, 2500, levels, jumps=0.1, better=0.1), stream(rng, 1200, levels)
    plan = market.Plan(first=34_203.0, last=day.messages.time[-1] - 85, every=1.7, wait=25.0, shares=250, levels=levels)
    run = market.run(pieces(feed_of(day.messages, other.messages), rng), plan, trace=["S1"])
    got, ref = run.orders, reference(day, plan)
    assert len(got) * len(ALL_MODELS) == len(ref) > 2000

    row = run.stocks.set_index("symbol").loc["S1"]
    assert row["orders"] == len(got) and run.stocks["symbol"].tolist() == ["S1", "S2"]
    summary = {r["model"]: r for r in summarize_markouts(ref)}
    for m in ALL_MODELS:
        r = ref[ref["model"] == m].reset_index(drop=True)
        assert np.array_equal(got["side"], r["side"]) and np.array_equal(got["price"], r["price"])
        assert np.array_equal(got["queue"], r["queue_ahead"]) and np.array_equal(got["mid"], r["mid0"])
        assert np.array_equal(got[f"filled_{m}"], r["filled_qty"]), m
        assert np.allclose(got[f"last_fill_{m}"], r["fill_time"], rtol=0, atol=1e-9, equal_nan=True)
        assert row[f"p_fill_{m}"] == pytest.approx(summary[m]["p_fill"], rel=1e-12)
        assert row[f"shares_{m}"] == pytest.approx(summary[m]["fill_frac"], rel=1e-12)
        for h in HORIZONS:
            assert np.allclose(got[f"mk_{h:g}_{m}"], r[f"mk_{h:g}"], rtol=1e-12, atol=1e-12, equal_nan=True), (m, h)
            assert row[f"mk_{h:g}_{m}"] == pytest.approx(summary[m][f"mk_{h:g}"], rel=1e-9)
            assert row[f"mk_{h:g}_{m}_bps"] == pytest.approx(summary[m][f"mk_{h:g}_bps"], rel=1e-9)
    assert np.array_equal(got["lean"], r["lean"]) and run.leans["lean"].tolist() == 2 * list(market.LEANS)
    for lean, part in run.leans[run.leans["symbol"] == "S1"].set_index("lean").iterrows():
        mine = {r["model"]: r for r in summarize_markouts(ref[ref["lean"] == lean])}
        assert part["orders"] == mine["fifo"]["n_orders"] > 50
        for m in ALL_MODELS:
            assert part[f"p_fill_{m}"] == pytest.approx(mine[m]["p_fill"], rel=1e-12)
            assert part[f"mk_10_{m}_bps"] == pytest.approx(mine[m]["mk_10_bps"], rel=1e-9)
    # the streams do exercise the queue: whole fills, parts, and every way an order can end
    fifo = ref[ref["model"] == "fifo"]
    assert (fifo["filled_qty"] > 0).mean() > 0.15 and ((fifo["filled_qty"] > 0) & (fifo["fill_frac"] < 1)).any()
    assert set(fifo["end_reason"]) >= {End.FILLED, End.TIMEOUT}


def test_the_streams_above_reach_every_ending():
    ends: set[int] = set()
    for seed in range(8):
        levels, rng = 2 + seed, np.random.default_rng(1000 + seed)
        day = stream(rng, 2500, levels, jumps=0.1, better=0.1)
        ends |= set(order_markouts(day, sample_orders(day, 1.7, 25.0), models=("fifo",))["end_reason"])
    assert ends >= {End.FILLED, End.TIMEOUT, End.LEVEL_EXIT, End.HALT}  # a crossed book has its own test below


# ------------------------------------------------------------------ small feeds with known answers
MID, T0 = 500_000, 34_300  # $50.00; seconds after midnight
PLAN = market.Plan(first=T0, last=T0 + 20, every=10, wait=5, shares=100)  # three decisions


class Feed:
    def __init__(self, symbol: bytes = b"S1"):
        self.bodies = [directory(1, symbol)]

    def put(self, seconds: float, kind: bytes, layout: str, *values) -> Feed:
        t = round(seconds * NS)
        self.bodies.append(struct.pack(">cHHHI" + layout, kind, 1, 0, t >> 32, t & 0xFFFFFFFF, *values))
        return self

    def add(self, seconds: float, ref: int, side: int, shares: int, price: int) -> Feed:
        return self.put(seconds, b"A", "QcI8sI", ref, b"B" if side > 0 else b"S", shares, b"S1", price)

    def bytes(self) -> bytes:
        return b"".join(struct.pack(">H", len(b)) + b for b in self.bodies)


def quoted() -> Feed:
    """A book of 300 shares on each side, one tick apart, from before the open."""
    return Feed().add(30_000, 1, 1, 300, MID).add(30_000, 2, -1, 300, MID + TICK)


def only(feed: Feed, plan: market.Plan = PLAN) -> tuple[pd.Series, pd.DataFrame]:
    run = market.run([feed.bytes()], plan, trace=["S1"])
    return run.stocks.iloc[0], run.orders


def test_a_silent_stock_still_gets_its_orders():
    row, orders = only(quoted())
    assert len(orders) == row["orders"] == 6 and row["quoted"] == 1.0
    assert (row["price_usd"], row["spread_ticks"], row["one_tick"], row["queue"]) == (50.005, 1.0, 1.0, 300.0)
    assert not orders[[f"filled_{m}" for m in ALL_MODELS]].to_numpy().any() and np.isnan(row["mk_10_fifo"])


def test_a_trade_fills_the_queue_from_the_front():
    f = quoted().put(T0 + 1, b"E", "QIQ", 1, 300, 0)  # everyone in front of our bid
    f.add(T0 + 2, 3, 1, 500, MID).put(T0 + 3, b"E", "QIQ", 3, 40, 0)  # someone behind us trades: we would have
    row, orders = only(f)
    bid = orders[(orders["decision_time"] == T0) & (orders["side"] == 1)].iloc[0]
    assert (bid["filled_touch"], bid["filled_fifo"], bid["filled_through"]) == (100, 40, 0)
    assert (bid["last_fill_touch"], bid["last_fill_fifo"]) == (T0 + 1, T0 + 3)
    assert bid["mk_10_fifo"] == pytest.approx(0.5)  # half a tick: bought at the bid, and the mid did not move
    assert row["in_part"] == 1.0 and row["trades"] == 2 and row["traded"] == 340


def test_an_order_is_not_placed_into_a_one_sided_or_a_crossed_book():
    row, orders = only(Feed().add(30_000, 1, 1, 300, MID))  # nobody sells
    assert len(orders) == row["orders"] == 0 and row["quoted"] == 0.0
    f = quoted().add(T0 - 1, 3, 1, 100, MID + 2 * TICK)  # quotes pile up during a halt
    f.put(T0 + 1, b"E", "QIQ", 3, 100, 0)
    row, orders = only(f)
    assert row["crossed"] == 1 / 3 and len(orders) == 6
    assert not orders.loc[orders["decision_time"] == T0, "filled_touch"].any()  # rejected, though its price traded


def test_a_halt_ends_every_order():
    f = quoted().put(T0 + 1, b"H", "8scc4s", b"S1", b"H", b" ", b"").put(T0 + 2, b"E", "QIQ", 1, 300, 0)
    _, orders = only(f)
    assert not orders.loc[orders["decision_time"] == T0, "filled_touch"].any()


def test_the_directory_says_what_a_stock_is():
    r = market.run([quoted().bytes()], PLAN).stocks.iloc[0]
    assert (r["symbol"], r["market"], r["issue"], r["etp"], r["test"], r["round_lot"]) == ("S1", "Q", "C", "N", 0, 100)


def test_a_broken_feed_is_an_error_and_a_stray_message_is_counted():
    whole = quoted().bytes()
    with pytest.raises(ValueError, match="inside a message"):
        market.run([whole[:-3]], PLAN)
    with pytest.raises(ValueError, match="message A has 35 bytes instead of 36"):
        market.run([whole + struct.pack(">H", 35) + b"A" + bytes(34)], PLAN)
    with pytest.raises(ValueError, match="without a type"):
        market.run([whole + bytes(2)], PLAN)
    stray = quoted().add(30_001, 1, 1, 50, MID).put(30_002, b"D", "Q", 77).put(30_003, b"E", "QIQ", 78, 5, 0)
    run = market.run([stray.bytes()], PLAN)
    assert run.feed["repeated"] == 1 and run.feed["unmatched"] == {"E": 1, "C": 0, "X": 0, "D": 1, "U": 0}
    assert run.stocks.iloc[0]["queue"] == 300.0  # neither changed the book


def test_an_error_of_the_source_reaches_the_caller():
    def broken():
        yield quoted().bytes()
        raise OSError("disk gone")

    with pytest.raises(OSError, match="disk gone"):
        market.run(broken(), PLAN)


def test_a_plan_that_makes_no_sense_is_refused():
    for bad in ({"every": 0}, {"wait": -1}, {"shares": 0}, {"levels": 0}):
        with pytest.raises(ValueError, match="plan"):
            market.run([], market.Plan(**bad))
