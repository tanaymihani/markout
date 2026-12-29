"""Report 10 against its own numbers, and its labels against the raw days."""

from __future__ import annotations

import re

import numpy as np
import pytest

from markout import results
from markout.learn import data as D
from markout.learn import study
from markout.lob import lobster

RES = results.load(study.NAME)


def test_the_two_mistakes_by_hand():
    """Four orders: both fill, only touch fills (earns 4), only touch fills (loses 1 on half the shares), neither."""
    k, q = D.LABELS.index("touch"), D.LABELS.index("fifo")
    filled, value = np.zeros((4, len(D.LABELS))), np.zeros((4, len(D.LABELS)))
    filled[:, k], filled[:, q] = [1, 1, 0.5, 0], [0.5, 0, 0, 0]
    value[:, k], value[:, q] = [-1, 4, -0.5, 0], [-1.5, 0, 0, 0]
    o = D.Orders(np.ones(4), np.zeros((4, len(D.FEATURES))), np.zeros((2, 0, 13)), value, filled, np.ones(4))
    v = study.mistakes(o)
    assert v["only"] == 0.5 and v["both"] == 0.25
    assert v["only_told"] / v["only_filled"] == pytest.approx(3.5 / 1.5)  # bps per filled share
    assert v["both_told"] / v["both_filled_told"] == pytest.approx(-1)
    assert v["both_true"] / v["both_filled_true"] == pytest.approx(-3)
    assert v["both_more"] == pytest.approx(-0.5 / 4)  # touch filled twice the shares, so half of its result is extra
    gap = (value[:, k] - value[:, q]).mean()
    assert gap == pytest.approx(v["only_told"] + v["both_told"] - v["both_true"])
    told, filled_as = D.lesson(value, filled, "invented")  # the queue, plus what only touch fills
    assert told.tolist() == [-1.5, 4, -0.5, 0] and filled_as.tolist() == [0.5, 1, 0.5, 0]
    told, filled_as = D.lesson(value, filled, "early")  # touch, but only where the queue fills too
    assert told.tolist() == [-1, 0, 0, 0] and filled_as.tolist() == [1, 0, 0, 0]


def test_blocks_keep_the_days_apart():
    days = [f"d{k}" for k in range(10)]
    for learn, stop, test in study.blocks(days):
        assert len(learn) == 7 and not {stop, *test} & set(learn) and stop not in test
    assert sorted(d for _, _, test in study.blocks(days) for d in test) == days
    for learn, stop, test in study.blocks(days, past=True)[1:]:  # the first block has no earlier day to stop on
        assert all(d < stop < min(test) for d in learn)


@pytest.mark.skipif(RES is None, reason="no saved results")
def test_the_text_says_what_the_numbers_say():
    models, versus, meta = RES["models"], RES["versus"], RES["meta"]
    worst, ten = meta["worst"], meta["shares"].index(0.1)
    touch, queue = models["trees/touch"], models["trees/fifo"]
    for kind in ("table", "trees", "net"):  # "expects a profit and takes a loss"
        m = models[f"{kind}/touch"]
        assert m["promise"]["lo"] > 0 > m["queue"]["mean"]
    assert queue["posted"]["mean"] < 0.01  # "next to nothing"
    assert (
        touch["by_stock"][worst]["queue"]["mean"] / len(meta["tickers"]) < 0.5 * touch["queue"]["mean"]
    )  # "most of it"
    assert meta["worst_paid"]
    for t in meta["worst_paid"]:  # "with a maker rebate it spreads to"
        s = touch["by_stock"][t]
        assert s["paid"]["queue"]["hi"] < 0 and s["paid"]["queue"]["mean"] < s["queue"]["mean"] - 0.01
    for m in ("trees/fifo", "net/fifo"):  # "not even for the 1% of the orders it likes best"
        assert all(c["mean"] < 0 for part in ("top", "top_rest") for c in models[m][part])
    assert queue["paid"]["queue"]["lo"] < 0 < queue["paid"]["queue"]["hi"]  # "which I cannot tell from zero"

    parts, later, per = RES["gap"], RES["later"], RES["per_share"]
    for part in ("all", "rest"):
        total = sum(parts[k][part]["mean"] for k in ("invented", "early", "more"))
        assert total == pytest.approx(parts["always"][part]["mean"], abs=5e-4)
    assert parts["long"]["all"]["mean"] > 0.8 * parts["early"]["all"]["mean"]  # "what counts is ..."
    assert per["invented"]["lo"] > 0 > per["real"]["hi"]
    assert all(c["lo"] > 0 for c in later["invented"]) and all(c["hi"] < 0 for c in later["real"])
    assert later["stays"]["mean"] + later["away"]["mean"] > 0.8  # "the price held or moved our way"
    assert later["long_told"]["lo"] > 0 > later["long_true"]["hi"]  # early marks book a gain, the real fills lose
    assert later["short"]["mean"] > 0.5 * later["early"]["mean"]  # "most of these leads are too short to matter"

    alone, early = models["trees/invented"], models["trees/early"]
    assert alone["promise"]["lo"] > 0 and alone["queue"]["mean"] < 0.5 * touch["queue"]["mean"]
    assert early["posted"]["mean"] < 0.01  # "stays out"
    both = alone["paid"]["queue"]["mean"] + early["paid"]["queue"]["mean"]
    assert touch["paid"]["queue"]["mean"] < both < 0  # "make each other worse"
    for x in ("through", "l2"):  # "leads to the same results", "rank as well"
        v = versus[f"trees/fifo - trees/{x}"]["all"]
        assert all(c["lo"] <= 0 <= c["hi"] for c in (v["queue"], v["paid"], v["top"][ten]))
    net = versus["net/fifo - trees/fifo"]["all"]
    assert net["queue"]["mean"] <= 0 and net["top"][ten]["lo"] < 0 < net["top"][ten]["hi"]  # "no better"
    messages = versus["net/fifo - plain/fifo"]["all"]  # "adds nothing I can measure"
    assert all(c["lo"] <= 0 <= c["hi"] for c in (messages["queue"], messages["paid"], *messages["top"]))
    assert touch["r2_own"]["mean"] < 0  # "does worse than the average"
    text = study.write(RES)
    assert not re.search(r"\b(nan|None|inf)\b|-0\.0+(?!\d)", text)


@pytest.mark.data
@pytest.mark.skipif("2019-01-30" not in lobster.itch_days(), reason="ITCH day not converted")
@pytest.mark.skipif(RES is None, reason="no saved results")
def test_the_labels_of_one_real_day_have_not_drifted():
    o = D.build(lobster.load_day("BKNG", "2019-01-30"))
    before = next(c for c in RES["cells"] if (c["day"], c["ticker"]) == ("2019-01-30", "BKNG"))
    for k, x in enumerate(D.LABELS):
        assert o.value[:, k].mean() == pytest.approx(before["always"][x], abs=1e-9)
        assert o.filled[:, k].mean() == pytest.approx(before["fills"][x], abs=1e-9)
    assert study.mistakes(o) == pytest.approx(before["mistakes"], abs=1e-9)
