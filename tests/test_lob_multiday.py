"""The many-days study runs end to end on converted ITCH days (two synthetic ones here)."""

import gzip

import numpy as np
import pytest
from test_lob_itch import random_feed

from markout.lob import itch, lobster, multiday
from markout.lob.fills import Orders, simulate
from markout.lob.synthetic import seeded_exchange

BID = 999_900  # the best bid of a seeded book


@pytest.fixture
def two_days(tmp_path, monkeypatch):
    monkeypatch.setattr(lobster, "ITCH_DIR", tmp_path)
    for name, seed in (("01302019.NASDAQ_ITCH50.gz", 1), ("03272019.NASDAQ_ITCH50.gz", 2)):
        src = tmp_path / name
        src.write_bytes(gzip.compress(bytes(random_feed(seed, n=6000).out)))
        itch.convert(src, ["TEST"], out_root=tmp_path)
    return lobster.itch_days()


def test_the_study_runs_and_its_numbers_add_up(two_days):
    assert two_days == ["2019-01-30", "2019-03-27"]
    res = multiday.run(two_days, ("TEST",))
    assert len(res["cells"]) == 2 and res["days"]["2019-01-30"]["unmatched"] == 0
    for c in res["cells"]:
        assert c["gap_bps"] == pytest.approx(c["mk10_bps"]["touch"] - c["mk10_bps"]["fifo"], nan_ok=True)
        assert c["p_fill"]["touch"] >= c["p_fill"]["fifo"] >= c["p_fill"]["through"]  # the models nest
        assert 0 <= c["l2_agrees"] <= 1
        assert c["l2_agrees"] + c["l2_fills_fifo_doesnt"] + c["fifo_fills_l2_doesnt"] == pytest.approx(1)
        assert [r["latency_s"] for r in c["latency"]] == list(multiday.LATENCIES)
        assert c["engine"]["messages_replayed"] > 0
    oos = res["oos"]["TEST"]["fifo"]
    assert [p["day"] for p in oos["per_day"]] == two_days  # each day scored once, chosen on the other
    assert np.isfinite(oos["oos"]["mean"])
    b = res["post_only"]
    assert b["dp_fill_pp"]["mean"] <= 0  # nobody gets more shares when others step back
    gaps = [c["post_only"]["mk10_bps"]["touch"] - c["post_only"]["mk10_bps"]["fifo"] for c in res["cells"]]
    assert b["gap_bps"]["mean"] == pytest.approx(np.nanmean(gaps))  # one of these small days has no queue fill left
    assert "07 · Many days" in multiday.write(res) and "08 · How wrong" in multiday.write_l2(res)


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("took_the_level", [True, False])
def test_a_post_only_order_steps_back_and_the_rest_of_a_market_order_does_not(side, took_the_level):
    """We rest at the best price behind one order. It goes, and someone from the other side comes to rest there."""
    ours = BID if side > 0 else BID + 200
    ex = seeded_exchange(levels=5, size=100)
    ex.submit(36_000.0, side, ours - 500 * side, 100)  # any message: we join after it
    if took_the_level:
        ex.market(36_001.0, -side, 100)
    else:
        ex.delete(36_001.0, ex.queues[side][ours][0])
    ex.submit(36_001.0, -side, ours, 60)
    day = lobster.Day("TEST", *ex.build())
    order = Orders.make([len(day) - 3], side, ours, 100)
    for model, shares in (("touch", 100), ("fifo", 60), ("l2", 60)):
        assert simulate(day.messages, day.book, order, model).filled_qty.tolist() == [shares], model
    there = multiday.post_only(day, side)
    left = simulate(there.messages, there.book, order, "fifo").filled_qty.tolist()
    assert left == ([60] if took_the_level else [0])
    assert (
        multiday.post_only(day, -side).messages.direction[-1] == -side
    )  # an order on that side sees one more behind it
