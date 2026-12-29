"""Questions about resting orders on the days of this disk: the answers are the simulator's own."""

import json

import numpy as np
import pytest

from markout import results
from markout.lob import explore, lobster
from markout.lob.fills import simulate
from markout.lob.l2 import match_cancels
from markout.lob.lobster import TICK
from markout.lob.markouts import SIZE, mid_at, order_markouts, sample_orders

XX = ["2020-01-02", "2020-01-03", "2020-01-06"]


def test_the_shares_of_right_fills_are_those_of_report_09():
    real = results.load("real_orders")["real"]
    for name, key in {"queue": "fifo", "l2": "tau=0.1", "touch": "touch", "through": "through"}.items():
        m = explore.FILL_MODELS[name]
        assert (m.right, m.invented) == (round(real[key]["exact"]["mean"], 3), round(real[key]["phantom"]["mean"], 3))


def test_lists_what_is_on_the_disk(disk):
    assert explore.stock_days() == [{"stock": s, "day": d} for s, d in sorted(disk, key=lambda k: (k[1], k[0]))]
    assert explore.check(" xx ", XX[::-1]) == ("XX", XX)
    for stock, days, why in (
        ("ZZ", XX, "no days of 'ZZ'; there are XX, YY"),
        ("../XX", XX, "no days of"),
        ("YY", XX, "no YY on '2020-01-03', '2020-01-06'; there are 2020-01-02"),
        ("XX", ["../2020-01-02"], "no XX on"),
        ("XX", [], "at least one day"),
        ("XX", [XX[0], XX[0]], "each day once"),
    ):
        with pytest.raises(ValueError, match=why):
            explore.check(stock, days)


def test_an_empty_disk_says_what_to_do(monkeypatch, tmp_path):
    monkeypatch.setattr(lobster, "LOBSTER_DIR", tmp_path / "a")
    monkeypatch.setattr(lobster, "ITCH_DIR", tmp_path / "b")
    with pytest.raises(ValueError, match="make lobster"):
        explore.look("INTC", ["2012-06-21"])


def test_every_order_is_the_report_grid(disk):
    """Without a rule: the same orders, fills and markouts as `order_markouts`, day by day."""
    out = explore.look("XX", XX)
    for name in ("queue", "touch", "through"):
        model = explore.FILL_MODELS[name].engine
        frames = [order_markouts(disk["XX", d], sample_orders(disk["XX", d]), models=(model,)) for d in XX]
        frames = [df[df["mid0"].notna()] for df in frames]
        got, orders = out["by_fill_model"][name], sum(len(df) for df in frames)
        assert out["orders"] == orders and out["share_of_all_orders"] == 1
        assert got["fill_rate"] == round(sum((df["filled_qty"] > 0).sum() for df in frames) / orders, 4)
        gain = [(df["filled_qty"] / SIZE * df["mk_10"].fillna(0) * TICK / df["mid0"]).sum() * 1e4 for df in frames]
        earned = got["earned_per_order_bps"]
        assert earned["value"] == round(sum(gain) / orders, 4) and earned["low"] < earned["value"] < earned["high"]
    never = out["by_fill_model"]["touch"]["share_of_its_fills_that_never_happen_in_the_queue"]
    real, claimed = (out["by_fill_model"][m]["fill_rate"] for m in ("queue", "touch"))
    assert (
        never == pytest.approx(1 - real / claimed, abs=1e-3) and f"{never:.0%} of its fills made up" in out["reading"]
    )
    json.dumps(out)  # plain numbers only


def test_the_l2_answer_uses_the_rule_of_report_09(disk):
    day = disk["YY", XX[0]]
    s = sample_orders(day)
    f = simulate(day.messages, day.book, s.orders, "l2", cancels=match_cancels(day.messages, day.book))
    got = explore.look("YY", XX[:1])["by_fill_model"]["l2"]["fill_rate"]
    assert got == round(float((f.filled_qty > 0)[np.isfinite(mid_at(day, s.decision_time))].mean()), 4)


def test_a_rule_picks_its_orders_and_groups_cover_them(disk):
    whole = explore.look("XX", XX[:2])
    some = explore.look("xx", XX[:2], "imbalance > 0", split_by="imbalance", groups=4)
    rest = explore.look("XX", XX[:2], "not imbalance > 0")
    assert some["orders"] + rest["orders"] == whole["orders"] and "five-minute blocks" in some["interval"]
    assert sum(g["orders"] for g in some["groups"]) == some["orders"] and some["groups"][0]["from"] > 0
    edges = [(g["from"], g["to"]) for g in some["groups"]]
    assert all(a[0] < a[1] <= b[0] for a, b in zip(edges, edges[1:])) and "fewer_groups" not in some  # rounded
    sizes = [g["orders"] for g in some["groups"]]
    assert len(sizes) == 4 and max(sizes) < 1.1 * min(sizes)
    total = sum(g["orders"] * g["by_fill_model"]["queue"]["earned_per_order_bps"]["value"] for g in some["groups"])
    assert total / some["orders"] == pytest.approx(
        some["by_fill_model"]["queue"]["earned_per_order_bps"]["value"], abs=1e-3
    )
    one = explore.look("XX", XX[:1], split_by="last_trade", groups=10)  # few different values make fewer groups
    values = np.unique(explore.grid("XX", XX[0]).columns["last_trade"])
    assert [(g["from"], g["to"]) for g in one["groups"]] == [(v, v) for v in values]
    assert sum(g["orders"] for g in one["groups"]) == one["orders"]
    assert one["fewer_groups"] == f"{len(values)} instead of 10: orders with the same last_trade stay together"


def test_groups_of_equal_size_that_never_part_equal_values():
    spread = np.repeat([1.0, 2.0, 3.0, 16.0, np.nan], [8356, 680, 30, 8, 5])
    assert explore.cut(spread, 5) == [(1.0, 1.0), (2.0, 16.0)]  # one spread in nine out of ten orders
    assert explore.cut(np.array([-1.0, 1.0, 1.0, -1.0]), 2) == [(-1.0, -1.0), (1.0, 1.0)]
    assert explore.cut(np.arange(100.0), 4) == [(0.0, 24.0), (25.0, 49.0), (50.0, 74.0), (75.0, 99.0)]
    assert explore.cut(np.full(7, 3.0), 3) == [(3.0, 3.0)] and explore.cut(np.full(3, np.nan), 3) == []
    x = np.random.default_rng(0).normal(size=9999).astype(np.float32)
    sizes = [((x >= lo) & (x <= hi)).sum() for lo, hi in explore.cut(x, 10)]
    assert sum(sizes) == 9999 and max(sizes) - min(sizes) <= 1


def test_the_sentence_says_how_sure_each_number_is():
    def by(queue, touch, made_up=0.25):
        keys = ("value", "low", "high")
        return {
            "queue": {"earned_per_order_bps": dict(zip(keys, queue))},
            "touch": {
                "earned_per_order_bps": dict(zip(keys, touch)),
                "share_of_its_fills_that_never_happen_in_the_queue": made_up,
            },
        }

    assert explore._reading(by((-0.08, -0.21, 0.05), (0.11, -0.04, 0.26))) == (
        "In the queue an order earned -0.0800 bps on average (not distinguishable from zero), before fees and rebates. "
        "Filled at the touch it would seem to earn +0.1100 (not distinguishable from zero), with 25% of its fills made up."
    )
    text = explore._reading(by((-0.2, -0.3, -0.1), (0.2, 0.1, 0.3), None))
    assert "(a loss)" in text and text.endswith("+0.2000 (a gain).")
    assert "too few observations" in explore._reading(by((8.2, None, None), (8.2, None, None)))


def test_a_rule_that_picks_nothing_or_makes_no_sense(disk):
    none = explore.look("XX", XX[:1], "spread_ticks < 0")
    assert none["orders"] == 0 and none["reading"] == "The rule picks no order."
    with pytest.raises(ValueError, match="no column named 'spred'"):
        explore.look("XX", XX[:1], "spred > 1")
    with pytest.raises(ValueError, match="no column named 'spred'"):
        explore.look("XX", XX[:1], split_by="spred")
    with pytest.raises(ValueError, match="between 2 and 10"):
        explore.look("XX", XX[:1], split_by="imbalance", groups=1)


def test_columns_are_described_and_in_range(disk):
    rows = {r["column"]: r for r in explore.column_ranges("XX", XX[0])}
    assert list(rows) == list(explore.COLUMNS)
    for r in rows.values():
        q = r["quantiles_5_25_50_75_95"]
        assert r["meaning"] and q == sorted(q)
    assert min(rows["spread_ticks"]["quantiles_5_25_50_75_95"]) >= 1
    assert (
        -1
        <= rows["imbalance"]["quantiles_5_25_50_75_95"][0]
        < 0
        < rows["imbalance"]["quantiles_5_25_50_75_95"][-1]
        <= 1
    )


def test_follow_gives_the_fate_of_the_grid_orders(disk):
    """The same orders one by one, by the clock and at the best price."""
    day = disk["XX", XX[0]]
    s = sample_orders(day)
    n = len(s.orders) // 2
    pick = np.linspace(0, n - 1, 25).astype(int)
    asked = [explore.Order(float(s.decision_time[k]), side) for k in pick for side in (1, -1)]
    got = explore.follow("XX", XX[0], asked)
    df = order_markouts(day, s, models=("fifo", "touch")).set_index(["model", "order"])
    for row, (k, side) in zip(got, [(k, side) for k in pick for side in (1, -1)]):
        i = k if side > 0 else k + n
        assert row["price"] == s.orders.price[i] / 1e4 and row["side"] == ("buy" if side > 0 else "sell")
        for name, m in (("queue", "fifo"), ("touch", "touch")):
            want = df.loc[(m, i)]
            assert row[name]["filled"] == want["filled_qty"]
            if want["filled_qty"]:
                assert row[name]["last_fill"] == explore.clock(want["fill_time"])
                assert row[name]["markout_bps"]["10s"] == round(want["mk_10"] * 100 / s.orders.price[i] * 1e4, 3)
        assert row["shares_ahead_at_start"] == df.loc[("fifo", i), "queue_ahead"]
        assert row["queue"]["ended"] in explore.ENDED
    json.dumps(got)


def test_follow_takes_any_price_size_and_wait(disk):
    day = disk["XX", XX[0]]
    at = 40_000.0
    b = day.book
    i = lobster.state_index(day.messages.time, np.array([at]))[0]
    bid, ask = b.bid_price[i, 0] / 1e4, b.ask_price[i, 0] / 1e4
    deep, crossing = explore.follow(
        "XX", XX[0], [explore.Order(at, 1, bid - 0.02, 500, 5.0), explore.Order(at, 1, ask)]
    )
    assert (deep["best_bid"], deep["best_ask"], deep["shares"]) == (round(bid, 4), round(ask, 4), 500)
    assert deep["price"] == round(bid - 0.02, 4) and deep["queue"]["ended"] in ("filled", "timeout", "level exit")
    assert crossing["queue"]["ended"] == crossing["touch"]["ended"] == "rejected"  # it would have traded at once
    # a time before the open spoils only that order
    early, same = explore.follow(
        "XX", XX[0], [explore.Order(3 * 3600.0, 1), explore.Order(at, 1, bid - 0.02, 500, 5.0)]
    )
    assert same == deep and early["queue"]["ended"] == early["touch"]["ended"] == "no market" in explore.ENDED
    assert early["time"] == "03:00:00.000000" and early["hours_of_this_day"].startswith("09:")
    assert explore.follow("XX", XX[0], [explore.Order(3 * 3600.0, 1)]) == [early]


def test_the_clock():
    assert explore.clock(34_500.25) == "09:35:00.250000" and explore.clock(57_599.9999996) == "16:00:00.000000"
