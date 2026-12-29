"""Inputs and labels of report 10: nothing after the decision is used, and both sides look alike."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from markout.learn import data as D
from markout.lob.fills import simulate
from markout.lob.l2 import match_cancels
from markout.lob.lobster import DUMMY_ASK, DUMMY_BID, OPEN, SESSION, Book, Day, Messages
from markout.lob.markouts import order_markouts, sample_orders
from markout.lob.synthetic import random_stream


def synthetic_day(seed: int, n_events: int = 6000) -> Day:
    """A random book without halts whose messages are spread over the whole session."""
    m, b = random_stream(np.random.default_rng(seed), n_events=n_events, levels=10)
    ok = (m.type != 7) & (b.bid_price[:, 4] > 0) & (b.ask_price[:, 4] < DUMMY_ASK)
    m = Messages(*(getattr(m, f)[ok] for f in Messages.__dataclass_fields__))
    b = Book(*(getattr(b, f)[ok] for f in Book.__dataclass_fields__))
    t = OPEN + 1 + (m.time - m.time[0]) / (m.time[-1] - m.time[0]) * (SESSION[1] + 200 - OPEN)
    return Day("TEST", replace(m, time=t), b)


@pytest.fixture(scope="module")
def day() -> Day:
    return synthetic_day(1)


def test_shapes_and_labels(day):
    o = D.build(day)
    n = len(o)
    assert o.x.shape == (n, len(D.FEATURES)) and np.isfinite(o.x).all()
    assert o.events.shape == (n // 2, D.EVENTS, len(D.EVENT_COLUMNS)) and o.events.dtype == np.int8
    assert (o.side[: n // 2] == 1).all() and (o.side[n // 2 :] == -1).all()
    touch, through, l2, fifo, touch_pulled, fifo_pulled = o.filled.T
    assert (touch >= fifo).all() and (fifo >= through).all()  # each rule fills whatever the stricter one fills
    assert (touch >= touch_pulled).all() and (fifo >= fifo_pulled).all() and (touch_pulled >= fifo_pulled).all()
    assert ((l2 > 0) != (fifo > 0)).any()  # the estimate is an estimate
    assert (o.value[o.filled == 0] == 0).all()


def test_labels_are_the_fills_and_markouts_of_the_other_reports(day):
    o, s = D.build(day), sample_orders(day)
    marks = order_markouts(day, s, ("touch", "through", "fifo"))
    for model, f in marks.groupby("model"):
        k = D.LABELS.index(str(model))
        assert np.array_equal(o.filled[:, k], f["fill_frac"])
        np.testing.assert_allclose(o.value[:, k], (f["fill_frac"] * f["mk_10_bps"]).fillna(0.0), atol=1e-12)
    guess = simulate(day.messages, day.book, s.orders, "l2", cancels=match_cancels(day.messages, day.book))
    assert np.array_equal(o.filled[:, D.LABELS.index("l2")], guess.filled_qty / s.orders.size)


def test_an_order_is_pulled_when_its_price_is_no_longer_the_best(day):
    s, best = sample_orders(day), {1: day.book.bid_price[:, 0], -1: day.book.ask_price[:, 0]}
    o, p, time = s.orders, D.pulled(day, s).orders, day.messages.time
    assert (p.max_wait <= o.max_wait).all() and (p.max_wait < o.max_wait).any()
    for j in range(0, len(o), 97):
        n, end = o.place_idx[j], time[o.place_idx[j]] + p.max_wait[j]
        seen = np.flatnonzero(time[n:] < end) + n  # while the order rests, and the message that ends it
        moved, last = best[int(o.side[j])][seen] != o.price[j], time[seen] == time[seen[-1]]
        assert not moved[~last].any()  # the quote stood until the last instant
        assert moved[last].any() == (p.max_wait[j] < o.max_wait[j])


def test_a_hidden_trade_is_told_by_its_price():
    """The feed calls them all buys. Quotes 100.00 to 100.04, and hidden trades below, at and above the middle."""
    px = np.array([1_000_000, 1_000_100, 1_000_200, 1_000_300, 1_000_000])
    m = Messages(
        time=np.arange(5) + OPEN,
        type=np.array([5, 5, 5, 5, 4], dtype=np.int8),
        order_id=np.zeros(5, dtype=np.int64),
        size=np.full(5, 100),
        price=px,
        direction=np.ones(5, dtype=np.int8),
    )
    quote = Book(*(np.full((5, 1), v) for v in (1_000_400, 100, 1_000_000, 100)))
    assert D.resting_side(Day("TEST", m, quote)).tolist() == [1, 1, 0, -1, 1]


@pytest.mark.parametrize("cut", [0.3, 0.6, 0.9])
def test_nothing_after_the_decision_is_used(day, cut):
    """Replace every later message and book row by nonsense: the inputs up to then must not move."""
    m, b = day.messages, day.book
    c = int(cut * len(m))
    rng = np.random.default_rng(0)
    after = np.arange(len(m)) > c
    fake = replace(
        m,
        type=np.where(after, 1, m.type).astype(np.int8),
        size=np.where(after, rng.integers(1, 10**5, len(m)), m.size),
        price=np.where(after, m.price[::-1] + 700, m.price),
        direction=np.where(after, -m.direction, m.direction).astype(np.int8),
    )
    wrong = Book(*(np.where(after[:, None], getattr(b, f) + 1300, getattr(b, f)) for f in Book.__dataclass_fields__))
    t = np.arange(SESSION[0], m.time[c], 5.0)
    assert len(t) > 100
    for f in (lambda d: D.features(d, t)[0], lambda d: D.features(d, t)[1], lambda d: D.event_windows(d, t)):
        assert np.array_equal(f(day), f(Day("TEST", fake, wrong)))


def test_the_ask_is_the_mirror_of_the_bid(day):
    """Turn the market upside down: a sell in one world is a buy in the other."""
    m, b = day.messages, day.book
    top = 2_000_000
    flipped = Day(
        "TEST",
        replace(m, price=top - m.price, direction=(-m.direction).astype(np.int8)),
        Book(ask_price=top - b.bid_price, ask_size=b.bid_size, bid_price=top - b.ask_price, bid_size=b.ask_size),
    )
    t = np.arange(SESSION[0], SESSION[1] - 120, 5.0)
    x, y = D.features(day, t)[0], D.features(flipped, t)[0]
    same = [k for k, name in enumerate(D.FEATURES) if name != "tick in bps"]  # the price level differs
    assert np.allclose(x[:, 0][:, same], y[:, 1][:, same], atol=1e-5)
    assert np.allclose(x[:, 1][:, same], y[:, 0][:, same], atol=1e-5)
    assert np.array_equal(D.mirror(D.event_windows(day, t)), D.event_windows(flipped, t))


def test_events_before_the_file_are_empty(day):
    t = np.array([day.messages.time[3] + 1e-6])
    e = D.event_windows(day, t)[0]
    assert (e[: D.EVENTS - 4] == 0).all() and (e[D.EVENTS - 4 :] != 0).any(1).all()


def test_dummy_prices_are_what_the_loader_uses():
    assert DUMMY_BID < 0 < DUMMY_ASK


def test_round_trip(tmp_path, monkeypatch, day):
    monkeypatch.setattr(D, "STORE", tmp_path)
    monkeypatch.setattr(D, "load_day", lambda ticker, d=None: day)
    D.prepare(("TEST", "2019-01-30"))
    a, b = D.build(day), D.load("TEST", "2019-01-30")
    assert all(np.array_equal(getattr(a, f), getattr(b, f)) for f in D.Orders.__dataclass_fields__)
