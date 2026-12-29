"""Study 11 on a made-up exchange whose answers are planted, and on one small raw file from end to end."""

import gzip
import json

import numpy as np
import pandas as pd
import pytest
from conftest import store
from test_lob_market import feed_of, stream

from markout import plotting, results
from markout import reporting as R
from markout.lob import exchange as X
from markout.lob import lobster, market
from markout.lob.markouts import HORIZONS

LEVEL, SLOPE = 0.31, 0.2  # the planted haircut
DAYS = [f"2020-01-{d:02d}" for d in range(6, 16)]


def made_up_exchange(stocks: int = 220, seed: int = 0) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """Ten days of tables like `simulate` writes, for stocks whose fill gap is LEVEL half-spreads plus SLOPE touch markouts."""
    rng = np.random.default_rng(seed)
    names = np.array([*X.TEN, *(f"S{k:03d}" for k in range(stocks - len(X.TEN) - 2)), "ZTEST", "QUIET"])
    n = len(names)
    half0, queue0, level = rng.lognormal(1.2, 0.6, n), rng.lognormal(1.0, 0.9, n), rng.normal(-0.3, 0.25, n)
    out = {}
    for day in DAYS:
        half = half0 * rng.lognormal(0, 0.1, n)
        price = rng.uniform(20, 200, n)
        s = pd.DataFrame(
            {
                "symbol": names,
                "etp": np.where(np.arange(n) % 9 == 0, "Y", "N"),
                "test": names == "ZTEST",
                "round_lot": 100,
                "price_usd": price,
                "quoted": 1.0,
                "crossed": 0.0,
                "trades": np.where(names == "QUIET", 999, 5000),
                "traded": 500_000,
                "spread_bps": 2 * half,
                "spread_ticks": np.maximum(2 * half * price / 100, 1),
                "typical_queue": queue0 * rng.lognormal(0, 0.1, n) * 100,
                "orders": 9074,
                "p_fill_touch": 0.4,
                "p_fill_fifo": 0.34,
                "p_fill_l2": 0.345,
                "shares_touch": 0.4,
                "shares_fifo": 0.32,
                "shares_l2": 0.33,
                "l2_only": 0.006,
                "fifo_only": 0.001,
                "touch_only_shares": 0.05,
            }
        )
        touch = half * (level + rng.normal(0, 0.05, n))
        gap = LEVEL * half + SLOPE * touch + half * rng.normal(0, 0.01, n)
        for h in HORIZONS:
            s[f"mk_{h:g}_touch_bps"], s[f"mk_{h:g}_fifo_bps"] = touch, touch - gap
            s[f"mk_{h:g}_l2_bps"], s[f"mk_{h:g}_touch_only_bps"] = touch - 0.95 * gap, half * 0.7
        leans = s.loc[s.index.repeat(3), ["symbol", "orders", "p_fill_touch", "p_fill_fifo"]].reset_index(drop=True)
        leans["lean"] = np.tile(market.LEANS, n)
        shift = np.tile([0.2, 0.0, -0.2], n) * np.repeat(half, 3)  # touch likes "against", the queue likes "with"
        leans["mk_10_touch_bps"] = np.repeat(touch, 3) + shift
        leans["mk_10_fifo_bps"] = np.repeat(touch - gap, 3) - shift
        out[day] = s, leans
    return out


@pytest.fixture
def tables(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "DIR", tmp_path)
    made = made_up_exchange()
    for day, (s, leans) in made.items():
        s.to_parquet(tmp_path / f"{day}.stocks.parquet")
        leans.to_parquet(tmp_path / f"{day}.leans.parquet")
        check = {"outcomes": 100, "other_shares": 0, "other_times": 6, "other_markouts": 18, "largest_ticks": 0.11}
        info = {"stocks": len(s), "orders": 100, "itch_messages": 10**9, "wall_seconds": 50.0, "check": check}
        (tmp_path / f"{day}.json").write_text(json.dumps(info))
    return made


def test_only_activity_decides_what_counts():
    s = made_up_exchange()[DAYS[0]][0]
    ok = X.eligible(s)
    assert s.loc[~ok, "symbol"].tolist() == ["ZTEST", "QUIET"]
    for column, value in {"round_lot": 1, "price_usd": 0.99, "quoted": 0.98, "crossed": 0.02, "trades": 999}.items():
        assert not X.eligible(s.assign(**{column: value})).any(), column
    results_only = {c: -1e9 for c in s.columns if c.startswith(("mk_", "p_fill", "shares_"))}
    assert X.eligible(s.assign(**results_only)).equals(ok)


def test_the_study_finds_what_was_planted(tables):
    res = X.study()
    gap, fix = res["gap"], res["correction"]
    d = pd.concat([s.iloc[:-2].assign(day=day) for day, (s, _) in tables.items()])
    per_stock = d.groupby("symbol")[["mk_10_touch_bps", "mk_10_fifo_bps"]].mean()
    assert gap["stock_days"] == len(d) and gap["stocks"] == 218
    diff = per_stock["mk_10_touch_bps"] - per_stock["mk_10_fifo_bps"]
    assert gap["share_positive"]["stocks"] == (diff > 0).mean()
    assert gap["pays"]["touch"][0] == (per_stock["mk_10_touch_bps"] > 0).sum() > 0
    assert gap["pays"]["fifo"][0] == (per_stock["mk_10_fifo_bps"] > 0).sum()
    assert all(a <= b for a, b in zip(gap["pays"]["fifo"], gap["pays"]["fifo"][1:]))  # a rebate only helps
    assert sum(g["stocks"] for g in gap["by_queue"]) == 218
    # the correction: the right form, the planted numbers, and an error far below the uncorrected one
    assert fix["best_form"] in ("touch markout", "queue + touch markout")
    assert fix["coefficients"]["touch markout"] == pytest.approx([LEVEL, SLOPE], abs=0.01)
    assert (
        fix["test"]["touch markout"]["median_half_spreads"] < 0.02 < 0.2 < fix["test"]["touch"]["median_half_spreads"]
    )
    assert fix["range"]["low"] < 0 < fix["range"]["high"] and 0.8 < fix["range"]["covers"] < 1
    # when to quote: touch always takes "against", the queue always "with", and that costs 0.4 half-spreads
    when = res["when"]
    assert when["differs"]["mean"] == 1 and when["noise"]["queue_against_itself"] == 0
    assert when["chosen"]["touch"]["against"] == when["chosen"]["fifo"]["with"] == 1
    assert when["cost"]["mean"] == pytest.approx(0.4 * (d["spread_bps"] / 2).mean(), rel=0.01)


def test_the_table_to_look_a_stock_up_in(tables):
    d = X.panel(X.days())
    t = X.stock_table(d[~((d["symbol"] == "S001") & (d["day"] > DAYS[1]))])  # two days are too few for a row
    assert len(t) == 217 and "S001" not in set(t["symbol"]) and t["symbol"].is_monotonic_increasing
    one, days = t.set_index("symbol").loc["INTC"], d[d["symbol"] == "INTC"]
    assert one["days"] == 10 and one["touch_bps"] == pytest.approx(days["touch"].mean(), abs=6e-4)
    assert one["queue_bps"] == pytest.approx(days["fifo"].mean(), abs=6e-4)
    assert one["queue_ci_bps"] == pytest.approx(2.262 * days["fifo"].std() / 10**0.5, abs=1e-3)  # t with 9 degrees
    assert one["half_spread_bps"] == pytest.approx(days["half"].mean(), abs=6e-4)


def test_the_two_halves_share_no_stock_and_no_day(tables):
    fit, test = X.halves(X.panel(X.days()))
    assert (
        not set(fit["symbol"]) & set(test["symbol"])
        and set(fit["day"]) == set(DAYS[:5])
        and set(test["day"]) == set(DAYS[5:])
    )
    assert len(fit) > 300 and len(test) > 300


def test_a_day_left_out_never_votes_on_itself(tables):
    """Give one day an absurd winner: it may be on that day's list only if it also won on the others."""
    d = X.panel(X.days())
    d.loc[(d["day"] == DAYS[3]) & (d["symbol"] == "S050"), ["touch", "fifo"]] = 1e6
    out = X.where_to_quote(d, n=1)
    day = next(p for p in out["per_day"] if p["day"] == DAYS[3])
    assert day["earned"]["fifo"] < 1e5 and day["promised"] < 1e5
    others = [p for p in out["per_day"] if p["day"] != DAYS[3]]
    assert all(p["promised"] < 1e5 for p in others) and len(others) == 9


def test_least_absolute_deviations_ignores_a_few_wild_values():
    rng = np.random.default_rng(1)
    n = 400
    d = pd.DataFrame({"half": 1.0, "touch": rng.normal(-0.3, 0.3, n), "queue_trades": 1.0, "spread_ticks": 2.0})
    d["p_fill_touch"], d["gap"] = 0.4, 0.3 + 0.17 * d["touch"]
    d.loc[:40, "gap"] = 50.0  # a tenth of the data is nonsense
    assert X.fit(d, "touch markout") == pytest.approx([0.3, 0.17], abs=1e-6)


def test_the_report_and_its_figures(tables, tmp_path, monkeypatch, capsys):
    out = tmp_path / "reports"
    monkeypatch.setattr(R, "REPORTS", out)
    monkeypatch.setattr(plotting, "FIGURES", out / "figures")
    monkeypatch.setattr(results, "RESULTS", out / "results")
    fixed = X.cross_validate  # the text is written for the form the real data chose
    monkeypatch.setattr(
        X, "cross_validate", lambda d: {k: v * (1 if k == "touch markout" else 9) for k, v in fixed(d).items()}
    )
    assert X.main([]) == 0
    text = (out / "11_whole_exchange.md").read_text()
    assert "nan" not in text and "None" not in text and f"minus {LEVEL:.2f} × the half-spread" in text
    figures = {p.name for p in (out / "figures").glob("*.png")}
    assert figures == {f"l_{n}{d}.png" for n in ("gap", "pays", "where", "haircut") for d in ("", "_dark")}
    assert all(f"figures/{n}" in text for n in figures)
    assert len(pd.read_csv(out / "results" / "whole_exchange_stocks.csv")) == 218
    assert X.main(["--from-results"]) == 0 and (out / "11_whole_exchange.md").read_text() == text


@pytest.mark.skipif(not market.available(), reason="C++ extension not built (make cpp)")
def test_from_the_raw_file_to_the_tables(tmp_path, monkeypatch, capsys):
    """A small ITCH file through `--simulate`; the traced stock is checked against the converted day."""
    rng = np.random.default_rng(7)
    a, b = (stream(rng, 6000, 10) for _ in range(2))
    raw = tmp_path / "01302019.NASDAQ_ITCH50.gz"
    raw.write_bytes(gzip.compress(feed_of(a.messages, b.messages)))
    monkeypatch.setattr(X, "DIR", tmp_path / "exchange")
    monkeypatch.setattr(X, "TEN", ("S1",))
    monkeypatch.setattr(lobster, "ITCH_DIR", tmp_path / "itch")
    store(a, tmp_path / "itch" / "2019-01-30")
    info = X.simulate(raw)
    assert X.days() == ["2019-01-30"] and info["stocks"] == 2
    s = pd.read_parquet(tmp_path / "exchange" / "2019-01-30.stocks.parquet")
    assert info["orders"] == s["orders"].sum() > 1000
    assert info["check"] == {
        "outcomes": 4 * int(s.loc[s["symbol"] == "S1", "orders"].iloc[0]),
        **{"other_shares": 0, "other_times": 0, "other_markouts": 0, "largest_ticks": pytest.approx(0, abs=1e-9)},
    }
    assert json.loads((tmp_path / "exchange" / "2019-01-30.json").read_text()) == info


def test_without_data_it_says_what_to_run(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "DIR", tmp_path / "none")
    monkeypatch.setattr(results, "RESULTS", tmp_path / "none")
    with pytest.raises(SystemExit, match="--simulate"):
        X.main([])
    with pytest.raises(SystemExit, match="no saved results"):
        X.main(["--from-results"])
