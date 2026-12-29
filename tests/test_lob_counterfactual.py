"""The queue model against the only complete answer there is: an exchange that runs twice, with and without our order.

A random list of incoming orders goes through a small exchange with price, display and time priority. The first run, without
our order, writes the feed a backtest would read. In the second run our order really stands in the book. As nobody reacts to
it, what it trades there is the truth, and the simulator has to find the same shares at the same times from the feed alone.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pytest

from markout.lob.fills import Orders, simulate
from markout.lob.lobster import check_consistency
from markout.lob.synthetic import SyntheticExchange

TICK = 100
MID = 1_000_000
OURS = 10**6  # the id of our order in the second run


@dataclass
class Venue:
    """Displayed orders trade before hidden ones at the same price, and earlier ones before later ones."""

    ex: SyntheticExchange = field(default_factory=lambda: SyntheticExchange(levels=60))
    hidden: dict[int, dict[int, int]] = field(default_factory=lambda: {1: {}, -1: {}})  # side -> price -> shares
    ours: dict[float, int] = field(default_factory=dict)  # time -> shares our order traded

    def best(self, side: int) -> int | None:
        """The best price of a side, hidden orders included."""
        prices = [p for p in (self.ex.best(side), *self.hidden[side]) if p is not None]
        return (max(prices) if side > 0 else min(prices)) if prices else None

    def order(self, t: float, oid: int, side: int, limit: int, size: int) -> None:
        """An incoming order trades up to its limit; what is left stands in the book."""
        while size and (p := self.best(-side)) is not None and (limit - p) * side >= 0:
            if p == self.ex.best(-side):
                front = self.ex.queues[-side][p][0]
                x = min(size, self.ex.orders[front][2])
                self.ex.execute(t, front, x)
                if front == OURS:
                    self.ours[t] = self.ours.get(t, 0) + x
            else:
                x = min(size, self.hidden[-side][p])
                self.hidden[-side][p] -= x
                if not self.hidden[-side][p]:
                    del self.hidden[-side][p]
                self.ex.hidden(t, p, x, 1)
            size -= x
        if size:
            self.ex.submit(t, side, limit, size, oid)


def play(venue: Venue, event: tuple) -> None:
    what, t, oid, *rest = event
    if what == "order":
        venue.order(t, oid, *rest)
    elif what == "hide":
        side, price, size = rest
        venue.hidden[side][price] = venue.hidden[side].get(price, 0) + size
    elif oid in venue.ex.orders:  # in the second run our order may have taken what stood there in the first
        left = venue.ex.orders[oid][2]
        if what == "delete" or rest[0] >= left:
            venue.ex.delete(t, oid)
        else:
            venue.ex.cancel(t, oid, *rest)


def market(rng: np.random.Generator, side: int, n: int = 250) -> tuple[Venue, list[tuple]]:
    """Random events and the exchange after them. Only `side`, the side of our orders, has hidden orders."""
    v, events = Venue(), []

    def do(*event) -> None:
        events.append(event)
        play(v, event)

    for k in range(6):
        s = 1 if k % 2 else -1
        do("order", 0.0, k + 1, s, MID - s * TICK * (1 + k // 2), 100 * int(rng.integers(1, 5)))
    for k in range(n):
        t, oid, s = float(k + 1), k + 100, 1 if rng.random() < 0.5 else -1
        own, other = v.ex.best(s), v.ex.best(-s)
        kind = rng.random()
        if own is None or other is None:
            do("order", t, oid, s, MID - s * TICK, 200)
        elif kind < 0.4:  # joins the book near its best price
            price = own - s * TICK * int(rng.integers(-1, 3))
            do("order", t, oid, s, price if (other - price) * s > 0 else own, int(rng.choice([1, 40, 100, 300])))
        elif kind < 0.6:
            old = int(rng.choice(sorted(v.ex.orders)))
            left = v.ex.orders[old][2]
            if left > 1 and rng.random() < 0.3:
                do("cancel", t, old, int(rng.integers(1, left)))
            else:
                do("delete", t, old)
        elif kind < 0.7 and v.ex.best(side) is not None:  # hidden at the best price of our side or a little behind it
            do("hide", t, 0, side, v.ex.best(side) - side * TICK * int(rng.integers(0, 2)), int(rng.choice([20, 150])))
        else:  # trades, sometimes past the best price; a rest stays in the book
            do("order", t, oid, s, other + s * TICK * int(rng.integers(0, 3)), int(rng.choice([5, 100, 300, 900])))
    return v, events


@pytest.mark.parametrize("seed", range(6))
def test_a_simulated_order_trades_what_a_real_one_would(seed):
    rng = np.random.default_rng(seed)
    side = 1 if seed % 2 else -1
    feed, events = market(rng, side)
    messages, book = feed.ex.build()
    assert check_consistency(messages, book).pass_rate == 1.0
    hidden_at_our_price = traded = 0
    for k in rng.choice(np.arange(20, len(events) - 40), 12, replace=False):  # our order joins after event k
        t = events[k][1]
        row = int(np.searchsorted(messages.time, t, side="right")) - 1
        price = int((book.bid_price if side > 0 else book.ask_price)[row, 0])
        real = Venue()
        for event in events[: k + 1]:
            play(real, event)
        if real.ex.best(side) != price:  # nobody is left on our side
            continue
        real.ex.submit(t, side, price, 250, OURS)
        for event in events[k + 1 :]:
            play(real, event)
        for engine in ("python", "auto"):
            f = simulate(messages, book, Orders.make([row], side, price, 250, np.inf), "fifo", engine=engine)
            got: dict[float, int] = {}
            for n, x in zip(f.part_idx, f.part_qty):
                got[float(messages.time[n])] = got.get(float(messages.time[n]), 0) + int(x)
            assert got == real.ours
        traded += bool(real.ours)
        hidden_at_our_price += any(messages.type[n] == 5 and messages.price[n] == price for n in f.part_idx)
    assert traded > 4
    if seed < 2:
        assert hidden_at_our_price > 0  # the case versions before 1.2 got wrong
