"""Fill models on hand-built LOBSTER-format scenarios with known answers.

Prices are in LOBSTER units (dollars x 10^4): P = $100.00, one tick = 100.
Each scenario seeds an ask at P + 1 tick and a bid at P - 1 tick, then builds the
queue at P that our hypothetical order joins.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from markout.lob.fills import ALL_MODELS, MODELS, End, Fills, Orders, simulate
from markout.lob.lobster import check_consistency
from markout.lob.synthetic import SyntheticExchange, random_stream, seeded_exchange

P, TICK = 1_000_000, 100
BUY, SELL = 1, -1


def base(ask_ticks: int = 1) -> SyntheticExchange:
    ex = SyntheticExchange()
    ex.submit(0.0, SELL, P + ask_ticks * TICK, 500)
    ex.submit(0.0, BUY, P - TICK, 500)
    return ex


def here(ex: SyntheticExchange) -> int:
    """Placement index: right after the last message written so far."""
    return len(ex.rows) - 1


def run(
    ex: SyntheticExchange, place: int, side: int, price: int, max_wait: float = 60.0, size: int = 100
) -> dict[str, Fills]:
    m, b = ex.build()
    assert check_consistency(m, b).pass_rate == 1.0  # the scenario itself is valid
    orders = Orders.make([place], side, price, size, max_wait)
    return {model: simulate(m, b, orders, model, engine="python") for model in ALL_MODELS}


def one(f: Fills) -> dict:
    return {k: getattr(f, k)[0].item() for k in Fills.FIELDS}


def far_message(ex: SyntheticExchange, t: float) -> None:
    """A message that touches nothing near P (a new ask level far away)."""
    ex.submit(t, SELL, P + 50 * TICK, 100)


def test_queue_ahead_cancelled_then_execution_fills_fifo():
    ex = base()
    a = ex.submit(1.0, BUY, P, 200)
    place = here(ex)  # we join behind A's 200 shares
    ex.cancel(2.0, a, 150)  # ahead: 200 -> 50
    ex.delete(3.0, a)  # ahead: 50 -> 0
    ex.submit(4.0, BUY, P, 300)  # B joins behind us
    ex.market(5.0, SELL, 100)  # executes B: in FIFO it would have hit us first
    far_message(ex, 100.0)
    r = run(ex, place, BUY, P)
    fifo = one(r["fifo"])
    assert fifo["queue_ahead"] == 200
    assert (fifo["filled_qty"], fifo["fill_time"], fifo["end_reason"]) == (100, 5.0, End.FILLED)
    assert fifo["fill_price"] == P
    assert one(r["touch"])["fill_time"] == 5.0  # first print at P
    through = one(r["through"])  # nothing traded beyond P
    assert (through["filled_qty"], through["end_reason"]) == (0, End.TIMEOUT)
    assert through["end_time"] == 61.0


def test_executions_consume_queue_ahead_before_filling_us():
    ex = base()
    ex.submit(1.0, BUY, P, 300)
    place = here(ex)  # 300 ahead
    ex.submit(2.0, BUY, P, 100)  # B, behind us
    ex.market(3.0, SELL, 250)  # A 250: ahead 300 -> 50
    ex.market(4.0, SELL, 100)  # A 50 (ahead -> 0), then B 50: we get 50
    ex.market(5.0, SELL, 20)  # B 20: we get 20 more
    far_message(ex, 100.0)
    r = run(ex, place, BUY, P)
    fifo = one(r["fifo"])
    assert fifo["filled_qty"] == 70
    assert fifo["fill_time"] == 5.0
    assert fifo["end_reason"] == End.TIMEOUT  # partial fill, then expired
    assert one(r["touch"])["fill_time"] == 3.0
    assert one(r["through"])["filled_qty"] == 0


def test_cancels_behind_us_do_not_shrink_queue_ahead():
    ex = base()
    ex.submit(1.0, BUY, P, 100)
    place = here(ex)
    b = ex.submit(2.0, BUY, P, 500)  # behind us
    ex.cancel(3.0, b, 300)
    ex.delete(4.0, b)
    ex.market(5.0, SELL, 100)  # executes A, exactly our queue ahead
    far_message(ex, 100.0)
    fifo = one(run(ex, place, BUY, P)["fifo"])
    assert fifo["filled_qty"] == 0  # counting B's cancels would have filled us here
    assert fifo["end_reason"] == End.TIMEOUT


def test_l2_fills_when_the_cancels_were_behind_us():
    """An L2 backtest cannot see where a cancel was; pro-rata it credits us with part of it."""
    ex = base()
    ex.submit(1.0, BUY, P, 300)  # A, ahead of us
    place = here(ex)
    b = ex.submit(2.0, BUY, P, 100)  # B, behind us
    ex.delete(3.0, b)  # FIFO: ahead stays 300. L2: ahead 300 - 100 * 300/400 = 225
    ex.market(4.0, SELL, 260)  # executes 260 of A
    far_message(ex, 100.0)
    r = run(ex, place, BUY, P)
    assert one(r["fifo"])["filled_qty"] == 0  # 40 of A still ahead
    l2 = one(r["l2"])
    assert (l2["filled_qty"], l2["fill_time"]) == (35, 4.0)  # 260 - 225, whole shares
    assert l2["queue_ahead"] == one(r["fifo"])["queue_ahead"] == 300


def test_l2_misses_fills_when_the_cancels_were_ahead():
    ex = base()
    a = ex.submit(1.0, BUY, P, 200)  # A, ahead
    place = here(ex)
    ex.submit(2.0, BUY, P, 200)  # B, behind
    ex.cancel(3.0, a, 150)  # FIFO: ahead 200 -> 50. L2: ahead 200 - 150 * 200/400 = 125
    ex.market(4.0, SELL, 100)  # A's last 50, then 50 of B: FIFO puts us before B
    far_message(ex, 100.0)
    r = run(ex, place, BUY, P)
    assert one(r["fifo"])["filled_qty"] == 50
    assert one(r["l2"])["filled_qty"] == 0  # 125 - 100 = 25 still "ahead"


def test_an_order_behind_us_that_trades_out_of_turn_does_not_move_us_up():
    ex = base()
    ex.submit(1.0, BUY, P, 300)  # A, ahead of us
    place = here(ex)
    b = ex.submit(2.0, BUY, P, 100)  # B, behind us
    ex.execute(3.0, b, 100)  # B trades first: a priority the feed does not show
    ex.market(4.0, SELL, 250)  # 250 of A: 50 still ahead of us
    far_message(ex, 100.0)
    r = run(ex, place, BUY, P)
    assert one(r["fifo"])["filled_qty"] == 0  # taking B's 100 out of the queue ahead would have filled us
    assert one(r["touch"])["fill_time"] == 3.0


def test_a_sweep_printed_out_of_queue_order_still_fills_us():
    def scenario(gap: float) -> dict:
        ex = base()
        a = ex.submit(1.0, BUY, P, 200)  # A, ahead of us
        place = here(ex)
        b = ex.submit(2.0, BUY, P, 300)  # B, behind us
        ex.execute(3.0, b, 70)
        ex.execute(3.0 + gap, a, 200)
        far_message(ex, 100.0)
        return one(run(ex, place, BUY, P)["fifo"])

    same = scenario(0.0)  # one order took A and 70 of B: we were between them
    assert (same["filled_qty"], same["fill_time"], same["end_reason"]) == (70, 3.0, End.TIMEOUT)
    assert scenario(0.001)["filled_qty"] == 0  # two separate trades: B jumped, then A traded


def test_l2_power_moves_cancels_behind_us():
    ex = base()
    ex.submit(1.0, BUY, P, 300)  # A, ahead of us
    place = here(ex)
    b = ex.submit(2.0, BUY, P, 100)  # B, behind us
    ex.cancel(3.0, b, 80)
    ex.market(4.0, SELL, 260)  # 260 of A
    far_message(ex, 100.0)
    m, book = ex.build()
    o = Orders.make([place], BUY, P)

    def filled(power: float) -> int:
        return int(simulate(m, book, o, "l2", engine="python", l2_power=power).filled_qty[0])

    # share of the cancel taken from ahead: (300/400)^n
    assert filled(1.0) == 20  # 300 - 60 = 240 ahead
    assert filled(2.0) == 5  # 300 - 45 = 255 ahead
    assert filled(math.inf) == 0  # nothing taken from ahead: right here, B was behind us
    for bad in (0.0, -1.0, math.nan):
        with pytest.raises(ValueError):
            filled(bad)


def test_l2_cancel_larger_than_what_is_behind_comes_from_ahead():
    ex = base()
    a = ex.submit(1.0, BUY, P, 300)
    place = here(ex)
    ex.submit(2.0, BUY, P, 100)  # 100 behind us
    ex.cancel(3.0, a, 250)  # must take at least 150 from ahead of us
    ex.market(4.0, SELL, 150)  # A's last 50, then B
    far_message(ex, 100.0)
    m, book = ex.build()
    o = Orders.make([place], BUY, P)
    r = {n: int(simulate(m, book, o, "l2", engine="python", l2_power=n).filled_qty[0]) for n in (1.0, math.inf)}
    assert r[math.inf] == 0  # 300 - 150 = 150 ahead, all of it traded
    assert r[1.0] == 37  # 300 - 187.5 = 112.5 ahead


def test_l2_shares_trade_through_and_quote_rules():
    ex = base()
    ex.submit(1.0, BUY, P, 500)
    place = here(ex)
    ex.market(2.0, SELL, 1100)  # through P: every model fills us
    far_message(ex, 100.0)
    r = run(ex, place, BUY, P)
    assert {m: one(r[m])["filled_qty"] for m in ALL_MODELS} == dict.fromkeys(ALL_MODELS, 100)


@pytest.mark.parametrize("side", [BUY, SELL])
def test_a_hidden_trade_at_our_price_reaches_us_once_the_displayed_orders_there_have_gone(side):
    ex = SyntheticExchange()
    ex.submit(0.0, -side, P + side * TICK, 500)
    ex.submit(0.0, side, P - side * TICK, 500)
    ex.submit(1.0, side, P, 100)
    place = here(ex)
    ex.hidden(
        2.0, P, 500, BUY
    )  # 100 displayed shares still stand at P, so this went to a hidden order of the other side
    ex.market(3.0, -side, 100)  # takes them ...
    ex.hidden(3.0, P, 60, BUY)  # ... and goes on to a hidden order at P: a displayed one, ours, would have come first
    far_message(ex, 100.0)
    r = run(ex, place, side, P)
    for model in ("fifo", "l2"):
        f = one(r[model])
        assert (f["filled_qty"], f["fill_time"], f["end_reason"]) == (60, 3.0, End.TIMEOUT)
    assert one(r["through"])["filled_qty"] == 0  # always last in line, behind hidden orders too
    touch = one(r["touch"])  # the optimist counts any print at our price
    assert (touch["filled_qty"], touch["fill_time"]) == (100, 2.0)


def test_timeout_is_strictly_after_the_deadline():
    ex = base()
    ex.submit(1.0, BUY, P, 100)
    place = here(ex)  # deadline = 1.0 + 10.0
    ex.submit(11.0, SELL, P + 3 * TICK, 100)  # exactly at the deadline: still alive
    at_deadline = here(ex)
    ex.market(12.0, SELL, 600)  # would fill everyone, but we are gone
    r = run(ex, place, BUY, P, max_wait=10.0)
    for model in MODELS:
        f = one(r[model])
        assert f["filled_qty"] == 0
        assert f["end_reason"] == End.TIMEOUT
        assert f["end_time"] == 11.0
        assert f["end_idx"] == at_deadline
        assert math.isnan(f["fill_time"]) and f["fill_idx"] == -1


def test_trade_through_our_price_fills_every_model():
    ex = base()
    a = ex.submit(1.0, BUY, P, 100)
    place = here(ex)
    ex.delete(2.0, a)  # the real level at P is gone; we would be alone there
    ex.market(3.0, SELL, 100)  # prints at P - 1 tick: the seller would have hit us
    r = run(ex, place, BUY, P)
    for model in MODELS:
        f = one(r[model])
        assert (f["filled_qty"], f["fill_time"], f["fill_price"]) == (100, 3.0, P)


def test_opposite_quote_reaching_our_price_fills_every_model():
    ex = base()
    a = ex.submit(1.0, BUY, P, 100)
    place = here(ex)
    ex.delete(2.0, a)
    ex.submit(3.0, SELL, P, 100)  # best ask now equals our bid
    r = run(ex, place, BUY, P)
    for model in MODELS:
        assert one(r[model])["fill_time"] == 3.0


def alone_at_p() -> tuple[SyntheticExchange, int]:
    """We joined behind 100 shares that have since been cancelled: the next seller has to trade with us first."""
    ex = base()
    a = ex.submit(1.0, BUY, P, 100)
    place = here(ex)
    ex.delete(2.0, a)
    return ex, place


def pieces(f: Fills) -> list[tuple[int, int]]:
    return list(zip(f.part_qty.tolist(), f.part_idx.tolist()))


def test_a_small_trade_past_our_price_fills_only_its_own_shares():
    ex, place = alone_at_p()
    ex.market(3.0, SELL, 7)  # prints at P - 1 tick
    small = here(ex)
    ex.market(4.0, SELL, 40)
    far_message(ex, 100.0)
    r = run(ex, place, BUY, P)
    assert {m: one(r[m])["filled_qty"] for m in ALL_MODELS} == {"touch": 100, "fifo": 47, "through": 47, "l2": 47}
    assert pieces(r["fifo"]) == [(7, small), (40, small + 1)]
    assert pieces(r["touch"]) == [(100, small)]  # the naive rule fills everything at once
    assert (one(r["fifo"])["fill_time"], one(r["fifo"])["end_reason"]) == (4.0, End.TIMEOUT)


def test_an_opposite_order_at_our_price_brings_only_its_own_shares():
    for shares, got in ((30, 30), (500, 100)):
        ex, place = alone_at_p()
        ex.submit(3.0, SELL, P, shares)
        far_message(ex, 100.0)
        r = run(ex, place, BUY, P)
        assert {m: one(r[m])["filled_qty"] for m in ALL_MODELS} == {
            "touch": 100,
            "fifo": got,
            "through": got,
            "l2": got,
        }


def test_a_buyer_who_takes_an_offer_below_our_bid_brings_us_nothing():
    ex = SyntheticExchange()
    ex.submit(0.0, SELL, P + TICK, 500)
    ex.submit(0.0, BUY, P - 3 * TICK, 500)
    a = ex.submit(1.0, BUY, P, 100)
    place = here(ex)
    ex.delete(2.0, a)
    ex.submit(3.0, SELL, P - TICK, 30)  # a seller who would have met our bid
    ex.market(4.0, BUY, 30)  # trades below our price, but with a buyer
    far_message(ex, 100.0)
    assert one(run(ex, place, BUY, P)["fifo"])["filled_qty"] == 30


@pytest.mark.parametrize("side", [BUY, SELL])
def test_a_hidden_trade_past_our_price_counts_whatever_side_the_feed_gives_it(side):
    ex = base()
    a = ex.submit(1.0, side, P, 100)
    place = here(ex)
    ex.delete(2.0, a)
    ex.hidden(3.0, P - side * TICK, 25, BUY)  # the feed marks every hidden trade as a buy
    far_message(ex, 100.0)
    r = run(ex, place, side, P)
    assert {m: one(r[m])["filled_qty"] for m in ALL_MODELS} == {"touch": 100, "fifo": 25, "through": 25, "l2": 25}


def test_the_pieces_of_a_fill_add_up_and_never_exceed_what_came():
    m, b = random_stream(np.random.default_rng(11), n_events=3000)
    idx = np.arange(20, len(m) - 50, 9)
    side = np.where(np.arange(len(idx)) % 2, BUY, SELL).astype(np.int8)
    price = np.where(side > 0, b.bid_price[idx, 0], b.ask_price[idx, 0])
    orders = Orders.make(idx, side, price, 100, 20.0)
    for model in ALL_MODELS:
        f = simulate(m, b, orders, model, engine="python")
        assert np.array_equal(np.bincount(f.part_order, f.part_qty, len(orders)), f.filled_qty), model
        assert np.all(f.part_qty > 0) and np.all(np.diff(f.part_idx) >= 0)
        last = np.full(len(orders), -1)
        last[f.part_order] = f.part_idx  # the later piece wins
        assert np.array_equal(last, f.fill_idx)
        if model != "touch":
            assert np.all(f.part_qty <= m.size[f.part_idx]), model
    assert len(f.part_qty) > (f.filled_qty > 0).sum()  # some orders were filled in several pieces


def test_level_exit_when_price_leaves_ten_visible_levels():
    ex = base(ask_ticks=20)
    place = here(ex)  # we join the bid at P - 1 tick
    for k in range(10):  # ten better bids push P - 1 tick to level 11
        ex.submit(1.0 + k, BUY, P + k * TICK, 100)
    ex.market(20.0, SELL, 10_000)  # a sweep that would reach us, too late
    r = run(ex, place, BUY, P - TICK)
    for model in MODELS:
        f = one(r[model])
        assert f["end_reason"] == End.LEVEL_EXIT
        assert f["end_time"] == 10.0 and f["filled_qty"] == 0


def test_sell_side_mirror():
    ex = base()
    a = ex.submit(1.0, SELL, P, 200)  # the ask at P is now the best
    place = here(ex)
    ex.delete(2.0, a)
    ex.submit(3.0, SELL, P, 300)  # behind us
    ex.market(4.0, BUY, 100)  # executes it: FIFO fills us
    far_message(ex, 100.0)
    r = run(ex, place, SELL, P)
    fifo = one(r["fifo"])
    assert (fifo["queue_ahead"], fifo["filled_qty"], fifo["fill_time"]) == (200, 100, 4.0)
    assert one(r["through"])["filled_qty"] == 0


def test_orders_that_would_cross_or_sit_outside_the_book_are_rejected():
    ex = base()
    place = here(ex)
    ex.submit(1.0, BUY, P - 5 * TICK, 100)
    m, b = ex.build()
    orders = Orders.make([place, place], [BUY, SELL], [P + TICK, P - TICK])
    for model in MODELS:
        assert np.all(simulate(m, b, orders, model, engine="python").end_reason == End.REJECTED)


def test_many_concurrent_orders_match_one_at_a_time():
    m, b = random_stream(np.random.default_rng(7), n_events=500)
    rng = np.random.default_rng(8)
    idx = np.sort(rng.integers(0, len(m) - 1, 40))
    side = rng.choice([BUY, SELL], 40).astype(np.int8)
    price = np.where(side > 0, b.bid_price[idx, 0], b.ask_price[idx, 0])
    orders = Orders.make(idx, side, price, 100, rng.uniform(1, 30, 40))
    for model in MODELS:
        together = simulate(m, b, orders, model, engine="python")
        for k in range(len(orders)):
            alone = simulate(
                m,
                b,
                Orders.make(idx[k : k + 1], side[k : k + 1], price[k : k + 1], 100, orders.max_wait[k : k + 1]),
                model,
                engine="python",
            )
            for field in Fills.FIELDS:
                a, c = getattr(together, field)[k], getattr(alone, field)[0]
                assert a == c or (np.isnan(a) and np.isnan(c)), (model, k, field)


def test_fill_models_nest_and_are_deterministic():
    m, b = random_stream(np.random.default_rng(3), n_events=2000)
    rng = np.random.default_rng(4)
    idx = np.sort(rng.integers(0, len(m) - 1, 300))
    side = rng.choice([BUY, SELL], 300).astype(np.int8)
    price = np.where(side > 0, b.bid_price[idx, 0], b.ask_price[idx, 0])
    orders = Orders.make(idx, side, price, 100, 20.0)
    touch, fifo, through = (simulate(m, b, orders, k, engine="python") for k in MODELS)
    assert np.all(fifo.filled_qty <= touch.filled_qty)
    assert np.all(through.filled_qty <= fifo.filled_qty)
    both = (fifo.filled_qty > 0) & (touch.filled_qty > 0)
    # touch fills in one go at the first print; FIFO can only be later
    assert np.all(fifo.fill_idx[both] >= touch.fill_idx[both])
    assert simulate(m, b, orders, "fifo", engine="python").equals(fifo)


def test_bad_inputs_raise():
    ex = base()
    m, b = ex.build()
    with pytest.raises(ValueError):
        simulate(m, b, Orders.make([len(m)], BUY, P - TICK), "fifo", engine="python")
    with pytest.raises(ValueError):
        simulate(m, b, Orders.make([0], BUY, P - TICK), "queue", engine="python")


def test_latency_delays_the_order_but_keeps_the_decision_price():
    from markout.lob.lobster import Day, state_index
    from markout.lob.markouts import sample_orders

    m, b = random_stream(np.random.default_rng(4), n_events=3000, levels=5)
    day = Day("TEST", m, b)
    window = (float(m.time[0]), float(m.time[-1]))
    now = sample_orders(day, every=2.0, max_wait=10.0, session=window)
    late = sample_orders(day, every=2.0, max_wait=10.0, session=window, latency=0.5)
    k = len(late.orders)
    assert 0 < k <= len(now.orders)
    t = late.decision_time
    assert np.array_equal(late.orders.place_idx, state_index(m.time, t + 0.5))
    assert np.allclose(m.time[late.orders.place_idx] + late.orders.max_wait, t + 0.5 + 10.0)
    decided = state_index(m.time, t)
    assert np.array_equal(
        late.orders.price, np.where(late.orders.side > 0, b.bid_price[decided, 0], b.ask_price[decided, 0])
    )
    zero = sample_orders(day, every=2.0, max_wait=10.0, session=window, latency=0.0)
    assert np.array_equal(zero.orders.place_idx, now.orders.place_idx)  # no latency: as before


@pytest.mark.parametrize(
    ("ahead", "behind", "leave", "power"),
    [((300,), (100, 7), (2, 0, 1), 1.0), ((50,), (200,), (0, 1), 2.0), ((100,), (200,), (1, 0), 3.0)],
)
def test_l2_rounding_error_never_costs_a_share(ahead, behind, leave, power):
    """Everyone else at our price cancels, so the next trade of our size must fill us completely. Before
    1.2 the estimate of the shares left ahead was 1e-14 instead of 0 here, and 99 of 100 filled."""
    ex = seeded_exchange(levels=5, size=1000)
    px = ex.best(1) + 100
    others = [ex.submit(34_300.0, 1, px, q) for q in ahead]
    at = len(ex.rows) - 1
    ex.submit(34_301.0, 1, px, 100)  # ours
    others += [ex.submit(34_302.0, 1, px, q) for q in behind]
    for k in leave:
        ex.delete(34_303.0, others[k])
    ex.market(34_304.0, -1, 100)
    messages, book = ex.build()
    ours = Orders.make(np.array([at]), 1, px, 100, 60.0, in_feed=True)
    for engine in ("python", "auto"):
        assert simulate(messages, book, ours, "l2", engine, l2_power=power).filled_qty[0] == 100
