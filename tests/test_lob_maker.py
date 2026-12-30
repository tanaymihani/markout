"""A market maker in every stock (cpp/maker.cpp) against a Python version, fill by fill.

The Python version hands every order it sends to `fills.simulate_python` and walks through the messages: it takes the
fills as they come, looks at the book, and decides what it wants to have in the market. It knows nothing of the C++ one."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from test_lob_execution import deep_stream, on_a_window, settled, sweep
from test_lob_market import MID, NS, T0, feed_of, pieces, quoted

from markout.lob import itch, lobster, maker, market
from markout.lob.fills import ALL_MODELS, Orders, simulate_python
from markout.lob.lobster import DUMMY_ASK, DUMMY_BID, TICK, Book, Messages, MsgType
from markout.lob.maker import MARKS, Policy, Shift

pytestmark = pytest.mark.skipif(not market.available(), reason="C++ extension not built (make cpp)")

POLICIES = (
    Policy(delay=0.0),
    Policy(limit=100, delay=0.3),
    Policy(aside=0.3, limit=300, delay=0.02),
    Policy(0.5, 1000, 1.5),
)


class Reference:
    """One policy under one fill model."""

    def __init__(self, m: Messages, book: Book, shift: Shift, policy: Policy, model: str):
        self.m, self.book, self.shift, self.policy, self.model = m, book, shift, policy, model
        self.quotes: dict[int, dict | None] = {1: None, -1: None}
        self.position, self.pending, self.trades, self.sent = 0, None, [], 0
        self.cash = self.edge = 0.0
        halted, self.halted = False, []
        for kind, price in zip(m.type.tolist(), m.price.tolist()):
            halted = price != 1 if kind == MsgType.HALT else halted
            self.halted.append(halted)
        self.walk()

    def see(self, i: int) -> dict | None:
        """The best price and size of each side after message i, or None if nobody should quote on them."""
        b = self.book
        bid, ask = int(b.bid_price[i, 0]), int(b.ask_price[i, 0])
        if bid == DUMMY_BID or ask == DUMMY_ASK or bid >= ask or self.halted[i]:
            return None
        return {1: (bid, int(b.bid_size[i, 0])), -1: (ask, int(b.ask_size[i, 0]))}

    def think(self, i: int, now: float) -> None:
        view, change = self.see(i), {}
        for side, q in self.quotes.items():
            want, size = None, q["left"] if q else self.shift.shares
            if view and side * self.position + size <= self.policy.limit:
                price, shown = view[side]
                want = price if shown >= self.policy.aside * (view[1][1] + view[-1][1]) else None
            if want != (q["price"] if q else None):
                change[side] = (want, q is not None)
        self.pending = (now + self.policy.delay, change) if change else None

    def change(self, i: int) -> None:
        """The change that was on its way arrives after message i."""
        now, change = self.pending
        view = self.see(i)
        for side, (want, had) in change.items():
            q = self.quotes[side]
            if had and q is None:  # filled in the meantime
                continue
            left = q["left"] if had else self.shift.shares
            self.quotes[side] = None
            if want is None or view is None or side * want >= side * view[-side][0]:
                continue
            f = simulate_python(self.m, self.book, Orders.make([i], side, want, left, 1e9), self.model)
            self.quotes[side] = {
                "price": want,
                "left": left,
                "fills": dict(zip(f.part_idx.tolist(), f.part_qty.tolist())),
            }
            self.sent += 1
        self.think(i, now)

    def walk(self) -> None:
        T, first, last = self.m.time.tolist(), self.shift.first, self.shift.last
        start = int(np.searchsorted(self.m.time, first, side="right"))
        self.think(start - 1, first)
        mids = 0.5 * (self.book.bid_price[:, 0] + self.book.ask_price[:, 0])
        done = settled(self.m)  # it looks at the book when all messages with the same time are in
        good = [bool(done[i]) and self.see(i) is not None for i in range(len(T))]
        mid = next((mids[i] for i in range(start - 1, -1, -1) if good[i]), 0.0)
        for i in range(start, len(T)):
            while self.pending and self.pending[0] < min(T[i], last) - 1e-9:
                self.change(i - 1)
            if T[i] > last:
                break
            for side, q in self.quotes.items():
                if q and i in q["fills"]:
                    n = q["fills"][i]
                    self.trades.append((T[i], side, n, q["price"]))
                    self.position += side * n
                    self.cash -= side * n * q["price"]
                    self.edge += side * n * (mid - q["price"])
                    q["left"] -= n
                    if q["left"] == 0:
                        self.quotes[side] = None
            if self.m.type[i] == MsgType.HALT:
                self.quotes = {1: None, -1: None}
            mid = mids[i] if good[i] else mid
            if self.pending is None and done[i]:
                self.think(i, T[i])
        self.taken, side = abs(self.position), 1 if self.position > 0 else -1
        self.cash += side * sweep(self.book, i - 1, -side, self.taken)


@pytest.mark.parametrize("seed", range(5))
def test_every_fill_matches_the_reference(seed):
    rng = np.random.default_rng(900 + seed)
    (m, book), (other, _) = deep_stream(rng, 1100), deep_stream(rng, 400)
    shift = Shift(34_203.0, m.time[-1] - 70, policies=POLICIES)
    run = maker.run(pieces(feed_of(m, other), rng), shift, trace=["S1"])
    filled = 0
    for a, policy in enumerate(POLICIES):
        for b, model in enumerate(ALL_MODELS):
            ref = Reference(m, book, shift, policy, model)
            mine = run.trades[(run.trades["policy"] == a) & (run.trades["model"] == b)]
            what = f"{policy}, {model}"
            assert len(mine) == len(ref.trades), what
            assert np.allclose(
                mine[["time", "side", "shares", "price"]], np.array(ref.trades).reshape(-1, 4), atol=1e-6
            ), what
            assert (run.added[0, a, b], run.taken[0, a, b]) == (sum(t[2] for t in ref.trades), ref.taken), what
            assert run.orders[0, a, b] == ref.sent, what
            assert run.cash[0, a, b] * 1e4 == pytest.approx(ref.cash, abs=1e-3), what
            assert run.edge[0, a, b] * 1e4 == pytest.approx(ref.edge, abs=1e-3), what
            held = np.cumsum(mine["side"] * mine["shares"])
            assert held.abs().max() <= policy.limit or mine.empty
            filled += len(mine)
    assert filled > 150


def test_fills_are_marked_to_the_mid_later_on():
    rng = np.random.default_rng(77)
    m, book = deep_stream(rng, 1500)
    run = maker.run([feed_of(m)], Shift(34_203.0, m.time[-1] - 20, policies=POLICIES), trace=["S1"])
    mids = 0.5 * (book.bid_price[:, 0] + book.ask_price[:, 0])
    empty = (book.bid_price[:, 0] == DUMMY_BID) | (book.ask_price[:, 0] == DUMMY_ASK)
    index = np.maximum.accumulate(np.where(empty | ~settled(m), 0, np.arange(len(mids))))  # the last mid there was
    for (a, b), t in run.trades.groupby(["policy", "model"]):
        for h, horizon in enumerate(MARKS):
            i = np.searchsorted(m.time, t["time"] + horizon + 1e-9, side="right") - 1
            want = (t["side"] * t["shares"] * (mids[index[i]] - t["price"])).sum()
            assert run.marked[0, a, b, h] * 1e4 == pytest.approx(want, abs=1e-3)


@pytest.mark.data
@pytest.mark.slow
@pytest.mark.skipif("2019-12-30" not in lobster.itch_days(), reason="ITCH day not converted")
def test_a_real_stock_day_matches_the_reference(monkeypatch):
    """AMZN, where the best price moves all the time: C++ on the raw feed of the exchange, Python on the converted files."""
    raw, k = itch.ITCH_RAW / "12302019.NASDAQ_ITCH50.gz", ALL_MODELS.index("fifo")
    if not raw.exists():
        pytest.skip("raw ITCH day not downloaded")
    shift = Shift(policies=(Policy(), Policy(aside=0.3)))
    run = maker.run(itch.feed(raw), shift, only=["AMZN"], trace=["AMZN"])
    day = lobster.load_day("AMZN", "2019-12-30")
    m = replace(day.messages, time=np.round(day.messages.time * NS) / NS)

    def ten_minutes(m, book, orders, model):  # longer than any of these orders lives
        return on_a_window(m, book, replace(orders, max_wait=np.array([600.0])), model)

    monkeypatch.setitem(globals(), "simulate_python", ten_minutes)
    for a, policy in enumerate(shift.policies):
        ref = Reference(m, day.book, shift, policy, "fifo")
        mine = run.trades[(run.trades["policy"] == a) & (run.trades["model"] == k)]
        assert len(mine) == len(ref.trades) > 1000 and run.orders[0, a, k] == ref.sent > 20_000
        assert np.allclose(mine[["time", "side", "shares", "price"]], np.array(ref.trades), rtol=0, atol=1e-6)
        assert run.edge[0, a, k] * 1e4 == pytest.approx(ref.edge, abs=1e-3)


# ------------------------------------------------------------------ small feeds with known answers
NOW = Policy(delay=0.0)


def one(feed, *policies: Policy, last: float = T0 + 60) -> maker.Run:
    return maker.run([feed.bytes()], Shift(T0, last, policies=policies), trace=["S1"])


def busy():
    """300 shares in front of the maker on each side, and 900 that join behind it."""
    return quoted().add(T0 + 0.5, 3, 1, 900, MID).add(T0 + 0.5, 4, -1, 900, MID + TICK)


def test_buying_at_the_bid_and_selling_at_the_ask_earns_the_spread():
    f = busy().put(T0 + 1, b"E", "QIQ", 1, 300, 0).put(T0 + 2, b"E", "QIQ", 3, 100, 0)  # those in front, then our turn
    f.put(T0 + 3, b"E", "QIQ", 2, 300, 0).put(T0 + 4, b"E", "QIQ", 4, 100, 0)
    run = one(f, NOW)
    fifo = ALL_MODELS.index("fifo")
    assert run.added[0, 0, fifo] == 200 and run.taken[0, 0, fifo] == 0
    assert run.cash[0, 0, fifo] == pytest.approx(1.0)  # a cent on 100 shares
    assert run.net(rebate=0.2, fee=0.3)[0, 0, fifo] == pytest.approx(1.4)
    assert run.edge[0, 0, fifo] == pytest.approx(1.0)


def test_what_it_holds_at_the_end_crosses_the_spread():
    run = one(busy().put(T0 + 1, b"E", "QIQ", 1, 300, 0).put(T0 + 2, b"E", "QIQ", 3, 100, 0), NOW)
    k = ALL_MODELS.index("fifo")
    assert (run.added[0, 0, k], run.taken[0, 0, k]) == (100, 100)
    assert run.cash[0, 0, k] == pytest.approx(0.0) and run.net(0.2, 0.3)[0, 0, k] == pytest.approx(-0.1)


def test_the_limit_stops_it():
    f = quoted()
    for k in range(6):
        f.put(T0 + 1 + k, b"E", "QIQ", 1, 10, 0)
    run = one(f, Policy(limit=100, delay=0.0), Policy(limit=300, delay=0.0), Policy(limit=1000, delay=0.0))
    assert run.added[0, :, 0].tolist() == [100, 300, 600]  # touch fills: a whole order at every trade
    assert run.added[0, :, 1].tolist() == [0, 0, 0]  # 240 shares are still in front of it


def test_it_steps_aside_when_its_side_is_thin_and_comes_back_at_the_end_of_the_queue():
    f = quoted().add(30_001, 9, 1, 300, MID - TICK)
    f.put(T0 + 1, b"X", "QI", 1, 250).put(T0 + 2, b"E", "QIQ", 1, 50, 0)  # the bid thins out and is taken
    f.add(T0 + 3, 3, 1, 400, MID).put(T0 + 4, b"E", "QIQ", 3, 400, 0)
    run = one(f, NOW, Policy(aside=0.3, delay=0.0), Policy(aside=0.3, delay=1.5))
    trades = run.trades[run.trades["model"] == 0].groupby("policy")["time"].apply(list)
    assert trades[0] == [T0 + 2, T0 + 4]  # always there
    assert trades[1] == [T0 + 4]  # it had left
    assert trades[2] == [T0 + 2]  # it was too slow to leave, and too slow to come back
    # two to begin with; the first two then follow the bid down, up and down again, the slow one only up and down
    assert run.orders[0, :, 1].tolist() == [5, 5, 4]


def test_an_order_that_is_replaced_never_looked_gone():
    f = quoted().add(30_001, 9, 1, 300, MID - 5 * TICK)
    f.put(T0 + 1, b"U", "QQII", 1, 3, 200, MID)  # those in front go to the back, at the same price
    run = one(f.put(T0 + 2, b"E", "QIQ", 3, 100, 0), NOW)
    k = ALL_MODELS.index("fifo")
    mine = run.trades[run.trades["model"] == k]
    # the maker is first in line now
    assert mine[["time", "price", "shares"]].to_numpy().tolist() == [[T0 + 2, MID, 100]]
    assert run.orders[0, 0, k] == 3  # a bid, an ask, and a new bid once the first is filled: it never moved


def test_a_large_order_is_judged_when_all_of_it_is_in():
    f = quoted().add(30_001, 3, 1, 100, MID - TICK).add(30_001, 4, 1, 300, MID - 2 * TICK)
    f.put(T0 + 1, b"E", "QIQ", 1, 300, 0).put(T0 + 1, b"E", "QIQ", 3, 100, 0)  # through two prices at once
    f.add(T0 + 2, 5, -1, 100, MID - 2 * TICK + 50)
    run = one(f.put(T0 + 3, b"E", "QIQ", 4, 100, 0), Policy(delay=0.5))
    touch = run.trades[run.trades["model"] == 0]
    assert touch[["time", "price"]].to_numpy().tolist() == [[T0 + 1, MID], [T0 + 3, MID - 2 * TICK]]
    # shares x the distance from the mid before the large order, half a tick, and then from the one before the next trade
    assert run.edge[0, 0, 0] * 1e4 == pytest.approx(100 * 0.5 * TICK + 100 * 25)


def test_a_halt_takes_its_orders_out():
    f = quoted().put(T0 + 1, b"H", "8scc4s", b"S1", b"H", b" ", b"").put(T0 + 2, b"E", "QIQ", 1, 10, 0)
    assert one(f, NOW).added.sum() == 0
    f.put(T0 + 3, b"H", "8scc4s", b"S1", b"T", b" ", b"").put(T0 + 4, b"E", "QIQ", 1, 10, 0)
    assert one(f, NOW).trades["time"].tolist() == [T0 + 4]


def test_a_shift_that_makes_no_sense_is_refused():
    for bad in (
        {"shares": 0},
        {"last": 5.0},
        {"policies": ()},
        {"policies": (Policy(aside=2),)},
        {"policies": (Policy(limit=10),)},
    ):
        with pytest.raises(ValueError, match="needs"):
            maker.run([], Shift(**bad))


def test_the_names_say_what_a_policy_does():
    names = [str(p) for p in (Policy(), Policy(0.3), Policy(0.3, 100), Policy(0, 500, 0.05))]
    assert names == ["always", "aside 0.3", "aside 0.3, 100 shares", "always, 50 ms"]
