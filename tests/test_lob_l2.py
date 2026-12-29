"""Matching the cancels of an aggregated feed to the orders they remove (`markout.lob.l2`)."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from markout.lob.fills import Orders, cpp_available, simulate
from markout.lob.l2 import NO_CANCEL, UNSEEN, match_cancels, match_sizes, true_cancels
from markout.lob.lobster import Book, Messages, MsgType
from markout.lob.synthetic import SyntheticExchange, random_stream, seeded_exchange

ENGINES = ["python", pytest.param("cpp", marks=pytest.mark.skipif(not cpp_available(), reason="not built"))]
PX = 999_900  # the best bid of a seeded book


def quiet_book() -> SyntheticExchange:
    return seeded_exchange(levels=5, size=1000)


def tail(messages: Messages, book: Book, k: int) -> tuple[Messages, Book]:
    """The stream without its first k messages: a file that starts in the middle of the day."""
    m = Messages(*(getattr(messages, f)[k:] for f in Messages.__dataclass_fields__))
    return m, Book(*(getattr(book, f)[k:] for f in Book.__dataclass_fields__))


@pytest.mark.parametrize("engine", ENGINES)
def test_a_size_that_is_unique_names_the_order(engine):
    ex = quiet_book()
    ids = [ex.submit(34_201.0 + k, 1, PX, size) for k, size in enumerate((100, 200, 300, 400))]
    for k in (2, 0, 3, 1):
        ex.delete(34_300.0 + k, ids[k])
    m, b = ex.build()
    got = match_cancels(m, b, engine=engine)
    assert np.array_equal(got[:, 0], true_cancels(m)[:, 0])
    assert (got[:, 0] >= 0).sum() == 4 and (got[m.type == MsgType.SUBMIT] == NO_CANCEL).all()


@pytest.mark.parametrize("engine", ENGINES)
def test_nothing_that_an_aggregated_feed_hides_is_read(engine):
    rng = np.random.default_rng(3)
    m, b = random_stream(rng, n_events=2000)
    cancel = (m.type == MsgType.CANCEL) | (m.type == MsgType.DELETE)
    masked = replace(
        m,
        order_id=rng.permutation(m.order_id),
        type=np.where(cancel, rng.choice([MsgType.CANCEL, MsgType.DELETE], len(m)), m.type).astype(np.int8),
    )
    assert np.array_equal(match_cancels(m, b, engine=engine), match_cancels(masked, b, engine=engine))


def test_young_orders_go_first_in_proportion_to_one_over_age():
    ex = quiet_book()
    ids = [ex.submit(t, 1, PX, 100) for t in (34_300.0, 34_303.0, 34_304.0)]
    ex.delete(34_305.0, ids[0])
    m, b = ex.build()
    at = np.arange(len(m) - 4, len(m) - 1)
    weight = 1 / (1.0 + np.array([5.0, 2.0, 1.0]))  # tau 1 s
    draws = np.array([match_cancels(m, b, tau=1.0, seed=s)[-1] for s in range(6000)])
    assert (draws[:, 0] != draws[:, 1]).all()

    def close(share, want, n):
        return abs(share - want) < 4 * math.sqrt(want * (1 - want) / n)

    for k in range(3):
        assert close((draws[:, 0] == at[k]).mean(), weight[k] / weight.sum(), len(draws))
        rest = draws[draws[:, 0] == at[k], 1]  # the second guess: the same weights among the others
        i, j = (x for x in range(3) if x != k)
        assert close((rest == at[i]).mean(), weight[i] / (weight[i] + weight[j]), len(rest))


@pytest.mark.parametrize("engine", ENGINES)
def test_shares_from_before_the_file_stand_in_front(engine):
    ex = quiet_book()  # 1000 shares rest at PX before the part of the stream we are given
    ex.submit(34_300.0, 1, PX, 300)
    ex.cancel(34_301.0, 1, 200)  # 200 of the first order: nothing we saw join has that size
    ex.submit(34_302.0, 1, PX, 50)
    ex.cancel(34_303.0, 8, 25)  # half of the 50, and 25 fits in the unseen block too
    m, b = tail(*ex.build(), 6)
    got = match_cancels(m, b, engine=engine)
    assert got[:, 0].tolist() == [NO_CANCEL, UNSEEN, NO_CANCEL, UNSEEN]
    assert true_cancels(m)[:, 0].tolist() == [NO_CANCEL, UNSEEN, NO_CANCEL, 2]


@pytest.mark.parametrize("engine", ENGINES)
def test_part_of_an_order_when_nothing_else_fits(engine):
    ex = quiet_book()
    big = ex.submit(34_300.0, 1, PX - 1000, 500)  # alone at a new price
    ex.cancel(34_301.0, big, 200)
    ex.delete(34_302.0, big)  # 300 left: an exact match again
    m, b = ex.build()
    assert match_cancels(m, b, engine=engine)[-2:].tolist() == [[6, UNSEEN], [6, UNSEEN]]


@pytest.mark.parametrize("engine", ENGINES)
def test_your_own_order_is_not_the_one_that_left(engine):
    """Two orders of 100, ours the younger. The other one is cancelled and a trade of 100 follows, so we fill."""
    ex = seeded_exchange(levels=5, size=1000)
    other = ex.submit(34_300.0, 1, PX + 100, 100)  # a new best bid
    ours = ex.submit(34_301.0, 1, PX + 100, 100)
    ex.delete(34_302.0, other)
    ex.market(34_303.0, -1, 100)
    m, b = ex.build()
    at = int(np.flatnonzero(m.order_id == ours)[0])
    fills = {}
    for known in (True, False):
        o = Orders.make(np.array([at - 1]), 1, PX + 100, 100, 60.0, in_feed=known)
        fills[known] = [
            int(simulate(m, b, o, "l2", engine, cancels=match_cancels(m, b, seed=s)).filled_qty[0]) for s in range(20)
        ]
    assert fills[True] == [100] * 20
    assert 0 in fills[False]  # the copy that does not know blames ours, as the younger one, most of the time
    # pro rata: with our own shares not counted as standing behind us, the whole cancel was in front
    known, unknown = (Orders.make(np.array([at - 1]), 1, PX + 100, 100, 60.0, in_feed=k) for k in (True, False))
    assert simulate(m, b, known, "l2", engine).filled_qty[0] == 100
    assert simulate(m, b, unknown, "l2", engine).filled_qty[0] == 50


@pytest.mark.parametrize("seed", range(4))
def test_true_origins_turn_the_l2_model_into_the_real_queue(seed):
    """In a strict queue, knowing which order each cancel removed is all that ids add."""
    rng = np.random.default_rng(seed)
    m, b = random_stream(rng, n_events=3000, levels=10, jumps=0.0)
    k = 400
    at = np.sort(rng.integers(0, len(m), k))
    side = rng.choice([1, -1], k).astype(np.int8)
    price = np.where(side > 0, b.bid_price[at, 0], b.ask_price[at, 0])
    o = Orders.make(at, side, price, rng.choice([1, 100, 300], k), rng.uniform(0, 60, k))
    fifo = simulate(m, b, o, "fifo")
    known = simulate(m, b, o, "l2", cancels=true_cancels(m))
    assert (fifo.filled_qty > 0).sum() > 50
    assert np.array_equal(fifo.filled_qty, known.filled_qty)
    assert np.array_equal(fifo.fill_time, known.fill_time, equal_nan=True)
    guess = simulate(m, b, o, "l2", cancels=match_cancels(m, b))
    prorata = simulate(m, b, o, "l2")
    assert (guess.filled_qty != fifo.filled_qty).sum() < (prorata.filled_qty != fifo.filled_qty).sum()


def matched_since(m: Messages, place: int, last: int) -> dict[int, bool]:
    """The size-match rule as its paper states it, for one order: keep the last additions at each price since
    it joined; a cancel is matched if one of them has its size, and uses that one up."""
    joined: dict[tuple[int, int], list[list]] = {}
    out = {}
    for n in range(place + 1, len(m)):
        queue = joined.setdefault((int(m.direction[n]), int(m.price[n])), [])
        if m.type[n] == MsgType.SUBMIT:
            queue.append([int(m.size[n]), True])
        elif m.type[n] in (MsgType.CANCEL, MsgType.DELETE):
            fits = [o for o in queue[-last:] if o[1] and o[0] == m.size[n]]
            if fits:
                fits[-1][1] = False
            out[n] = bool(fits)
    return out


@pytest.mark.parametrize("last", [2, 5, 32])
def test_size_match_is_the_published_rule_for_every_order_at_once(last):
    rng = np.random.default_rng(last)
    m, _ = random_stream(rng, n_events=1500)
    got = match_sizes(m, last)
    cancel = (m.type == MsgType.CANCEL) | (m.type == MsgType.DELETE)
    assert (got[~cancel] == NO_CANCEL).all() and (got[cancel] >= UNSEEN).all()
    seen = set()
    for place in rng.integers(0, len(m), 40).tolist():
        for n, matched in matched_since(m, place, last).items():
            assert matched == (got[n, 0] > place)
            seen.add(matched)
    assert seen == {True, False}


@pytest.mark.parametrize("engine", ENGINES)
def test_split_takes_a_share_of_every_cancel(engine):
    """1,000 shares ahead of us. An order of 200 joins behind and leaves, then 1,000 shares trade."""
    ex = quiet_book()
    ex.submit(34_300.0, -1, PX + 1000, 100)
    place = len(ex.build()[0]) - 1
    ex.delete(34_302.0, ex.submit(34_301.0, 1, PX, 200))
    ex.market(34_303.0, -1, 1000)
    m, b = ex.build()
    o = Orders.make(np.array([place]), 1, PX, 100, 60.0)
    filled = {
        split: int(simulate(m, b, o, "l2", engine, cancels=match_sizes(m), split=split).filled_qty[0])
        for split in ((0.0, 1.0), (0.1, 1.0), (0.25, 0.9))
    }
    assert filled == {(0.0, 1.0): 0, (0.1, 1.0): 20, (0.25, 0.9): 50}


@pytest.mark.parametrize("engine", ENGINES)
def test_bad_arguments(engine):
    m, b = random_stream(np.random.default_rng(0), n_events=50)
    for tau in (0.0, -1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="tau"):
            match_cancels(m, b, tau=tau, engine=engine)
    with pytest.raises(ValueError, match="seed"):
        match_cancels(m, b, seed=-1, engine=engine)
    with pytest.raises(ValueError, match="row-aligned"):
        match_cancels(m, tail(m, b, 1)[1], engine=engine)
    o = Orders.make(np.array([5]), 1, PX)
    with pytest.raises(ValueError, match="only apply to the l2 model"):
        simulate(m, b, o, "fifo", engine, cancels=match_cancels(m, b))
    with pytest.raises(ValueError, match="two guesses per message"):
        simulate(m, b, o, "l2", engine, cancels=np.zeros(3, np.int64))
    for split in ((-0.1, 1.0), (0.0, 1.1), (math.nan, 1.0)):
        with pytest.raises(ValueError, match="between 0 and 1"):
            simulate(m, b, o, "l2", engine, cancels=match_cancels(m, b), split=split)


@pytest.mark.parametrize("engine", ENGINES)
def test_an_empty_file(engine):
    m, b = random_stream(np.random.default_rng(0), n_events=10)
    empty = tail(m, b, len(m))
    assert match_cancels(*empty, engine=engine).shape == (0, 2)
    assert true_cancels(empty[0]).shape == (0, 2)
    assert match_sizes(empty[0]).shape == (0, 2)
