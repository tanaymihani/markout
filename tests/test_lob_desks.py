"""Study 12 on made-up desks whose answers are planted, and on one small raw file from end to end."""

import gzip
import json
import re
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from conftest import store
from test_lob_market import feed_of, stream

from markout import plotting, reporting, results
from markout.lob import desks as D
from markout.lob import exchange, execution, itch, lobster, maker, market
from markout.lob.execution import FIFTHS, Tactic, Work
from markout.lob.fills import ALL_MODELS
from markout.lob.lobster import Day, MsgType
from markout.lob.synthetic import random_stream

DAYS = [f"2020-01-{d:02d}" for d in range(6, 16)]
NAMES = np.array(sorted({*exchange.TEN, *D.PAPER, *(f"S{k:03d}" for k in range(75))}))
SPREAD = np.array([1.0, 3.0, 8.0])[np.arange(len(NAMES)) % 3]  # ticks
LINE = np.array([2.0, 6.0, 12.0, 20.0])[np.arange(len(NAMES)) // 3 % 4]  # the queue of the one-tick stocks, in trades
KIND = {"touch": -0.2, "fifo": 0.0, "through": 0.1, "l2": -0.01}  # what each model adds to the bill of a resting order


def planted(t: Tactic, one_tick: bool) -> float:
    """What a tactic costs in the queue, in units of crossing at once."""
    if t.wait == 0:
        return 1.0
    one_way = 0.02 * (t.peg and not t.back)
    if t.peg and t.thin == 0.3 and t.delay == execution.LATENCY:
        return (0.7 if t.wait == 60 else 0.5) + one_way if one_tick else 1.2
    base = 1.0 - t.wait / 1000 - 0.1 * t.peg + one_way + 0.02 * (t.lag > 0)
    return base + 0.3 * (t.thin > 0) + 0.3 * (t.tight > 0)  # post 60: 0.94, peg 60: 0.84, chase 60: 0.88, peg 300: 0.6


def made_up_tables(day: int) -> tuple[pd.DataFrame, dict]:
    """What `run_day` writes. Job 2: every fill model but the queue likes the even stocks, best of all with "aside 0.5"; the
    queue only likes every tenth stock, and only the policy that is always there."""
    rng, n = np.random.default_rng(day), len(NAMES)
    mid = rng.uniform(20, 200, n) * 1e4
    jobs = np.full((n, FIFTHS), 144.0)
    inverse = jobs / mid[:, None]
    half = SPREAD * 50 * rng.uniform(0.9, 1.1, n)  # 1/10,000 dollars; the noise is the same for all tactics
    share = np.array(
        [[[planted(t, s == 1.0) + KIND[m] * (t.wait > 0) for m in ALL_MODELS] for t in D.TACTICS] for s in SPREAD]
    )
    cost = (inverse * half[:, None])[:, :, None, None] * share[:, None]
    got = np.zeros((n, FIFTHS, len(D.TACTICS), len(ALL_MODELS)))
    got[:, :, 1:] = 0.5 * inverse[:, :, None, None]
    gain = np.full((n, len(D.POLICIES), len(ALL_MODELS)), -15.0)
    even, tenth = np.arange(n) % 2 == 0, np.arange(n) % 10 == 0
    for m in range(len(ALL_MODELS)):
        gain[even, 0, m], gain[even, 5, m] = 10.0, 20.0
    gain[:, :, D.QUEUE] = -15.0
    gain[tenth, 0, D.QUEUE] = 5.0
    zero = np.zeros_like(gain)
    tables = {"jobs": jobs, "inverse_mid": inverse, "cost": cost, "got": got, "cash": gain + 1, "edge": zero}
    tables |= {"marked": np.stack([gain, gain], axis=-1), "added": zero + 1000, "taken": zero, "orders": zero + 50}
    stocks = pd.DataFrame({"symbol": NAMES, "etp": "N", "jobs": jobs.sum(axis=1), "spoiled": 0, "price_usd": mid / 1e4})
    return stocks.assign(spread_ticks=SPREAD, dollars=1e6, queue_trades=np.where(SPREAD == 1, LINE, 2.0)), tables


@pytest.fixture
def disk(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "DIR", tmp_path)
    for k, day in enumerate(DAYS):
        stocks, tables = made_up_tables(k)
        stocks.to_parquet(tmp_path / f"{day}.parquet")
        np.savez(tmp_path / f"{day}.npz", **tables)
        info = {
            "date": day,
            "stocks": len(stocks),
            "messages": 10**8,
            "jobs": int(tables["jobs"].sum()),
            "orders": 10**6,
        }
        info |= {"shares": 10**6, "seconds": [60.0, 120.0]}
        info |= {"tactics": [str(t) for t in D.TACTICS], "policies": [str(p) for p in D.POLICIES]}
        (tmp_path / f"{day}.json").write_text(json.dumps(info))
    return tmp_path


def test_a_desk_pays_what_was_planted(disk):
    j, _, _ = D.load(D.days())
    assert j.known.sum() == len(NAMES) - 10 and not j.known[np.isin(NAMES, exchange.TEN)].any()
    r = D.trade(j)
    minute, five = (r["paid"][w]["before fees"] for w in ("60", "300"))
    for rule, one, others in (
        ("cross", 100, 100),
        ("post", 94, 94),
        ("peg", 84, 84),
        ("chase", 88, 88),
        ("simple", 84, 84),
        ("first round", 88, 88),  # it knew neither the order that also goes back nor one that follows and crosses early
        ("second round", 72, 88),
        ("tuned", 70, 84),
    ):
        assert minute[rule]["one tick"]["mean"] == pytest.approx(one), rule
        assert minute[rule]["above 5 ticks"]["mean"] == pytest.approx(others), rule
    assert five["peg"]["all"]["mean"] == pytest.approx(60) and five["tuned"]["one tick"]["mean"] == pytest.approx(50)
    assert minute["imbalance"]["all"]["mean"] == pytest.approx(94)
    less = r["less"]["60"]["before fees"]
    assert [less["post - peg"]["all"][k] for k in ("mean", "lo", "hi")] == pytest.approx([10, 10, 10])
    assert less["peg - chase"]["all"]["mean"] == pytest.approx(-4)
    assert less["peg - tuned"]["one tick"]["mean"] == pytest.approx(14)
    bills = r["bills"]["60"]["peg"]
    assert [bills[m]["mean"] for m in ("touch", "l2", "fifo", "through")] == pytest.approx([64, 83, 84, 94])
    assert r["filled"]["60"]["peg"]["fifo"]["mean"] == pytest.approx(0.5)
    lag = {kind: [r["lag"]["60"][kind][ms]["all"]["mean"] for ms in ("0", "5", "500")] for kind in ("peg", "chase")}
    assert lag["peg"] == pytest.approx([84, 86, 86]) and lag["chase"] == pytest.approx([86, 88, 88])
    touch, queue = (r["chosen by"]["60"]["before fees"][m] for m in ("touch", "fifo"))
    assert touch["tuned"]["promised"]["mean"] < touch["tuned"]["paid"]["mean"] - 19  # the same tactics, another bill
    assert touch["tuned"]["paid"] == queue["tuned"]["paid"]
    assert queue["tuned"]["promised"]["mean"] == pytest.approx(queue["tuned"]["paid"]["mean"], abs=1.0)
    assert touch["tuned"]["as the queue"] == j.known.sum()
    assert touch["simple"]["peg"] == touch["first round, simple"]["chase"] == j.known.sum()
    assert touch["simple"]["post"] == 0
    assert queue["simple"]["paid"]["mean"] == pytest.approx(84, abs=1e-6)
    fifths = r["activity"]["60"]
    assert sum(x["stocks"] for x in fifths) == j.known.sum() and all(x["dollars"] == 1e6 for x in fifths)
    assert [fifths[4][k]["mean"] for k in ("post", "peg", "chase")] == pytest.approx([94, 84, 88])
    assert r["paper"]["60"]["post"]["mean"] == pytest.approx(94) and r["paper"]["60"]["stocks"] == list(D.PAPER)
    queues = r["queues"]["60"]
    assert [q["stocks"] for q in queues] == [int((j.group("one tick") & (n == LINE)).sum()) for n in (2, 6, 12, 20)]
    assert queues[2]["saved by tuning"]["mean"] == pytest.approx(18)
    assert queues[2]["lost by touch"]["mean"] == pytest.approx(0)


def test_fees_are_what_an_exchange_charges(disk):
    j, _, _ = D.load(D.days())
    before, after = j.bill("before fees"), j.bill("after fees")
    k, peg = D.TACTICS.index(Tactic()), D.TACTICS.index(Tactic(60, peg=True))
    a_share = (after - before) / np.maximum(j.inverse_mid, 1e-30)[..., None, None]  # in 1/10,000 of a dollar
    assert a_share[..., k, :] == pytest.approx(30)  # 0.30 cents to take
    assert a_share[..., peg, :] == pytest.approx(0.5 * 30 - 0.5 * 20)  # half taken, half rested for 0.20 cents back


def test_the_later_days_have_no_say_in_what_is_chosen(disk):
    j, s, _ = D.load(D.days())
    before = D.rules(j, j.bill("before fees"), 60, D.QUEUE), D.quotes(s, s.expected(0.2), D.TOUCH, 8)
    rng = np.random.default_rng(0)
    j.cost[D.EARLY :] *= rng.uniform(0, 9, j.cost[D.EARLY :].shape)
    s.marked[60.0][D.EARLY :] = rng.normal(0, 1e6, s.marked[60.0][D.EARLY :].shape)
    after = D.rules(j, j.bill("before fees"), 60, D.QUEUE), D.quotes(s, s.expected(0.2), D.TOUCH, 8)
    assert all(np.array_equal(before[0][r], after[0][r]) for r in before[0])
    assert all(np.array_equal(a, b) for a, b in zip(before[1], after[1]))
    # and the early days have none in what is paid
    fixed, bill = D.fixed(j, Tactic(60)), j.bill("before fees")
    paid = D.versus_crossing(j, bill, fixed, j.group("all"))
    j.cost[: D.EARLY] = 1.0
    assert D.versus_crossing(j, j.bill("before fees"), fixed, j.group("all")) == paid


def test_a_tie_goes_to_the_simplest_tactic_and_not_to_rounding(disk):
    j, _, _ = D.load(D.days())
    peg, tight = (D.TACTICS.index(t) for t in (Tactic(60, peg=True), Tactic(60, peg=True, tight=0.5)))
    bill = j.bill("before fees")
    noise = 1e-12 * np.random.default_rng(0).choice([-1.0, 1.0], bill[..., tight, :].shape)
    bill[..., tight, :] = bill[..., peg, :] + noise * j.n[..., None]  # the same on every day but for the last digits
    wide = j.group("above 5 ticks")
    assert (D.cheapest(j, bill, D.within(60, D.EVERY), D.QUEUE)[wide] == peg).all()
    bill[: D.EARLY, ..., tight, :] -= 1e-8 * j.n[: D.EARLY, ..., None]  # 0.0001 bps cheaper is cheaper
    assert (D.cheapest(j, bill, D.within(60, D.EVERY), D.QUEUE)[wide] == tight).all()


def test_a_stock_needs_three_early_days_and_counts_only_on_its_own(disk):
    for day in DAYS[:3]:  # S007 counts on two early days, S008 on three
        s = pd.read_parquet(disk / f"{day}.parquet")
        gone = s["symbol"].isin(["S007", "S008"] if day != DAYS[0] else ["S007"])
        keep = np.flatnonzero(~gone)
        s.iloc[keep].to_parquet(disk / f"{day}.parquet")
        with np.load(disk / f"{day}.npz") as z:
            np.savez(disk / f"{day}.npz", **{k: z[k][keep] for k in z.files})
    j, s, _ = D.load(D.days())
    at = {x: int(np.flatnonzero(x == NAMES)[0]) for x in ("S007", "S008", "S009")}
    assert [bool(j.known[at[x]]) for x in at] == [False, True, True]
    assert np.isnan(s.cash[0, at["S007"]]).all() and not j.n[0, at["S007"]].any() and j.n[0, at["S008"]].all()
    tuned = D.rules(j, j.bill("before fees"), 60, D.QUEUE)["tuned"]
    assert (tuned[at["S008"]] == D.TACTICS.index(Tactic(60, peg=True))).all() or SPREAD[at["S008"]] == 1.0
    assert D.trade(j)["paid"]["60"]["before fees"]["peg"]["all"]["mean"] == pytest.approx(84)


def test_a_market_maker_goes_where_its_fill_model_sends_it(disk):
    _, s, _ = D.load(D.days())
    r = D.make(s)["0.20"]
    known = s.known
    even, tenth = (np.arange(len(NAMES)) % k == 0 for k in (2, 10))
    touch, queue = r["lists"]["touch, both"], r["lists"]["fifo, both"]
    assert touch["stocks"] == (even & known).sum() and queue["stocks"] == (tenth & known).sum()
    assert touch["policies"]["aside 0.5"] == touch["stocks"] and queue["policies"]["always"] == queue["stocks"]
    # 1,000 shares a day earn 0.20 cents each on top of the planted gains; the profit once closed is a dollar more
    assert touch["promised"]["mean"] == pytest.approx(22 * touch["stocks"])
    assert touch["paid"]["mean"] == pytest.approx(-13 * touch["stocks"])
    assert queue["promised"]["mean"] == queue["paid"]["mean"] == pytest.approx(7 * queue["stocks"])
    assert queue["realised"]["mean"] == pytest.approx(8 * queue["stocks"]) and queue["cents"]["mean"] == pytest.approx(
        0.7
    )
    assert r["gains"]["touch"]["always"] == (even & known).sum() and r["gains"]["fifo"]["best"] == (tenth & known).sum()
    assert r["gains"]["fifo"]["always, later days"] == r["gains"]["fifo"]["always, both"] == (tenth & known).sum()
    # the same days again and again, so a day left out says what the others said
    assert touch["left out"]["own"]["mean"] == pytest.approx(touch["promised"]["mean"])
    assert touch["left out"]["queue"]["mean"] == pytest.approx(touch["paid"]["mean"])
    # a maker that has to quote every stock: touch sends it aside in the even ones, where the queue pays 1.5 to 2 cents less
    m, extra = r["manners"]["all"], np.where(tenth, 20.0, 0.0)[even & known].sum() / known.sum() / 10
    assert m["fifo"]["stays"] == 1 and m["touch"]["stays"] == pytest.approx((~even & known).sum() / known.sum())
    assert m["fifo"]["against always"]["mean"] == 0 and m["touch"]["against always"]["mean"] == pytest.approx(-extra)


def test_a_policy_that_trades_elsewhere_is_no_better_for_it(disk):
    """Every policy loses the same a share in a stock, 1 cent in the even ones and 3 in the others. A maker that steps aside
    trades less where it loses little, so its average share looks worse. With fixed weights it does not."""
    _, s, _ = D.load(D.days())
    even = np.arange(len(NAMES)) % 2 == 0
    s.taken[:] = 0
    s.added[:, even, 5], s.added[:, even, 0] = 100.0, 1000.0
    a_share = np.where(even, 0.01, 0.03)[None, :, None, None]
    expected = -a_share * s.added
    expected[: D.EARLY, :, 5, D.TOUCH] *= 0.5  # touch fills like it best
    m = D.manners(s, expected, s.known)["touch"]
    assert m["stays"] == 0 and m["against always"]["mean"] == pytest.approx(0, abs=1e-12)
    policy = np.full(len(NAMES), 5)
    sums = [D.takings(x, s.known, policy, D.QUEUE, slice(D.EARLY, None))[0] for x in (expected, s.added)]
    assert 100 * sums[0] / sums[1] < m["paid"]["mean"] - 0.5  # what the plain average would have said


def test_a_later_day_follows_the_stocks_of_the_early_ones(tmp_path, monkeypatch):
    monkeypatch.setattr(exchange, "DIR", tmp_path)
    monkeypatch.setattr(exchange, "eligible", lambda s: s["trades"] >= 1000)
    trades = {"A": [2000, 2000, 2000, 10, 10, 10], "B": [2000, 2000, 10, 10, 10, 9000], "C": [2000] * 6}
    for k, day in enumerate(DAYS[:6]):
        names = [x for x in trades if (x, k) != ("C", 5)]  # C is not listed any more on the later day
        s = pd.DataFrame({"symbol": names, "trades": [trades[x][k] for x in names]})
        s.to_parquet(tmp_path / f"{day}.stocks.parquet")
        (tmp_path / f"{day}.json").write_text("{}")
    assert D.followed(DAYS[0]).index.tolist() == ["A", "B", "C"] and D.followed(DAYS[3]).index.tolist() == ["C"]
    # A counted on three early days. B trades most on the later day, but nobody knows that in the morning
    assert D.followed(DAYS[5]).index.tolist() == ["A"]


def test_closing_a_position_costs_half_the_spread_and_the_fee(disk):
    _, s, _ = D.load(D.days())
    s.taken[:] = 200
    assert s.realised(0.2) == pytest.approx(s.cash + 2.0 - 0.6)
    half = np.broadcast_to(SPREAD[None, :, None, None] * 0.005, s.cash.shape)
    assert s.expected(0.2) == pytest.approx(s.marked[60.0] + 2.0 - 0.6 - 200 * half)


def without_halts(d: Day, later: float = 0.0) -> Day:
    """The same stream with its halts left out, moved to a later moment of the day."""
    on = d.messages.type != MsgType.HALT
    m, b = (type(x)(*(getattr(x, f)[on] for f in type(x).__dataclass_fields__)) for x in (d.messages, d.book))
    return Day(d.ticker, replace(m, time=m.time + later), b)


def test_in_a_strict_queue_a_copy_gets_the_bill_of_the_real_order(tmp_path, monkeypatch):
    monkeypatch.setattr(lobster, "ITCH_DIR", tmp_path)
    monkeypatch.setattr(D, "REST", (0.0, 300.0))
    day = Day("XX", *random_stream(np.random.default_rng(5), 9000, 10, jumps=0.0, better=0.0))
    store(without_halts(day, later=1000), tmp_path / "2020-01-02")
    c = D.real_bill("2020-01-02", "XX")
    assert c["sampled"] > 300 and c["queue filled"] == c["real filled"] > 0.05
    assert c["queue"] == pytest.approx(c["real"], rel=1e-9) and c["queue, out of view"] == 0
    assert c["touch filled"] > c["real filled"] and c["touch"] != pytest.approx(c["real"], rel=0.01)


def test_what_leaves_the_levels_of_the_files_is_told_apart(monkeypatch):
    """Files that show three levels: the queue misses fills, and only because it lost sight of the order."""
    day = without_halts(Day("XX", *random_stream(np.random.default_rng(5), 9000, 3, jumps=0.0, better=0.0)), later=1000)
    monkeypatch.setattr(lobster, "load_day", lambda ticker, date: day)
    monkeypatch.setattr(D, "REST", (0.0, 300.0))
    c = D.real_bill("2020-01-02", "XX")
    assert c["queue filled"] < c["real filled"] and c["queue, out of view"] != 0
    assert c["queue"] - c["real"] == pytest.approx(c["queue, out of view"], rel=1e-9)


def real_orders() -> pd.DataFrame:
    """What `run_real_bills` writes for two stocks. In A the queue is closer to the truth, in B touch fills are."""
    off = {"A": {"queue": 0.01, "l2 matched": 0.02, "l2": 0.0, "touch": -0.1}}
    off["B"] = {"queue": 0.05, "l2 matched": 0.06, "l2": 0.04, "touch": -0.02}
    cells = [
        {
            "day": d,
            "ticker": t,
            "orders": 10,
            "sampled": 5,
            "median_rest": 12.0,
            "half": h,
            "real": h * (1.2 + 0.01 * k),
        }
        | {m: h * (1.2 + x + 0.01 * k) for m, x in off[t].items()}
        | {"queue, out of view": 0.03 * h}
        | {f"{m} filled": 0.2 for m in ("real", *D.BILLS)}
        for k, d in enumerate(DAYS)
        for t, h in (("A", 50.0), ("B", 400.0))
    ]
    return pd.DataFrame(cells)


def test_the_bills_of_many_days_are_compared_day_by_day():
    r = D.orders_that_existed(real_orders())
    assert r["orders"] == 200 and r["off"]["queue"]["mean"] == pytest.approx(3)
    assert r["off"]["touch"]["mean"] == r["off"]["touch"]["lo"] == pytest.approx(-6)
    assert r["bill"]["real"]["mean"] == pytest.approx(124.5) and r["by_stock"]["B"]["queue"] == pytest.approx(129.5)
    assert r["ticks"]["B"]["real"] == pytest.approx(4 * 1.245) and r["out of view"]["mean"] == pytest.approx(3)


def test_the_report_and_its_figures(disk, tmp_path, monkeypatch, capsys):
    out = tmp_path / "reports"
    monkeypatch.setattr(reporting, "REPORTS", out)
    monkeypatch.setattr(plotting, "FIGURES", out / "figures")
    monkeypatch.setattr(results, "RESULTS", out / "results")
    real_orders().to_parquet(disk / "real_orders.parquet")
    assert D.main([]) == 0
    text = (out / "12_trading_desks.md").read_text()
    assert not re.search(r"\bnan\b|\bNone\b|n/a|-0\.0\b", text)
    assert (
        "a desk that asks the queue pays 84% of the cost of crossing the spread at once" in text and "all but B" in text
    )
    figures = {p.name for p in (out / "figures").glob("*.png")}
    names = ("tactics", "bills", "real", "maker", "aside")
    assert figures == {f"m_{n}{d}.png" for n in names for d in ("", "_dark")} and all(
        f"figures/{n}" in text for n in figures
    )
    assert D.main(["--from-results"]) == 0 and (out / "12_trading_desks.md").read_text() == text


def test_it_says_what_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "DIR", tmp_path / "desks")
    monkeypatch.setattr(results, "RESULTS", tmp_path)
    for arguments, missing in (([], "too few simulated days"), (["--from-results"], "no saved results")):
        with pytest.raises(SystemExit, match=missing):
            D.main(arguments)


@pytest.mark.skipif(not market.available(), reason="C++ extension not built (make cpp)")
def test_from_the_raw_file_to_the_tables(tmp_path, monkeypatch):
    """A small ITCH file through both jobs. The tables are what the two engines return, for the stocks that count."""
    rng = np.random.default_rng(3)
    a, b = (without_halts(stream(rng, 5000, 10)) for _ in range(2))
    raw = tmp_path / "01302019.NASDAQ_ITCH50.gz"
    raw.write_bytes(gzip.compress(feed_of(a.messages, b.messages)))
    monkeypatch.setattr(exchange, "DIR", tmp_path / "exchange")
    monkeypatch.setattr(D, "DIR", tmp_path / "desks")
    with pytest.raises(SystemExit, match="markout.lob.exchange --simulate"):
        D.run_day(raw)
    monkeypatch.setattr(exchange, "TEN", ())
    exchange.simulate(raw)
    monkeypatch.setattr(exchange, "eligible", lambda s: s["symbol"] == "S2")
    monkeypatch.setattr(D, "Work", lambda **kw: Work(first=34_203, last=b.messages.time[-1] - 40, every=5, **kw))
    monkeypatch.setattr(D, "Shift", lambda **kw: maker.Shift(first=34_203, last=b.messages.time[-1] - 40, **kw))
    info = D.run_day(raw)
    assert D.days() == ["2019-01-30"] and info["stocks"] == 1 and info["jobs"] > 50 and info["shares"] > 0
    j, s, _ = D.load(D.days())
    direct = execution.run(itch.feed(raw), D.Work(tactics=D.TACTICS), only=["S2"])
    assert (
        j.symbols.tolist() == ["S2"]
        and np.allclose(j.cost[0], direct.cost, rtol=1e-6)
        and np.array_equal(j.n[0], direct.jobs)
    )
    again = maker.run(itch.feed(raw), D.Shift(policies=D.POLICIES), only=["S2"])
    assert np.array_equal(s.cash[0], again.cash) and np.array_equal(s.marked[10.0][0], again.marked[..., 0])
    assert s.realised(0.2)[0] == pytest.approx(again.net(0.2, D.TAKE))
    (tmp_path / "desks" / "2019-01-30.json").write_text(json.dumps(info | {"tactics": ["cross"]}))
    with pytest.raises(SystemExit, match="other tactics"):
        D.load(D.days())
