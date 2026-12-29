"""Study 11: every stock of the exchange. How big is the fill gap, what does it spoil, can it be corrected?

Reports 02 and 07 compared two ways to fill a resting order in a handful of stocks: at once when the market touches its
price, as most backtests do, or when its turn in the queue comes. `markout.lob.market` can put the same orders into every
stock NASDAQ trades, thousands of them, so three questions have an answer now:

- how large is the gap across the exchange, and which stocks have the large ones;
- does it only flatter a profit, or does it also lead to other decisions: which stocks to quote, and when;
- can someone who only has quotes and trades correct for it? A formula is fitted on half of the stocks and the five
  earlier days and tested once, on the other half and the five later days (`markout.lob.haircut` keeps it).

What counts as a stock here depends on its activity only (`eligible`), never on a result. Every interval treats a day as
one observation (`evaluation.days`).

    python -m markout.lob.exchange --simulate   # the raw feeds -> data/processed/exchange/, about a minute a day
    python -m markout.lob.exchange              # those tables  -> reports/11_whole_exchange.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Callable, Iterator
from functools import partial
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog

from markout import plotting as mp
from markout import reporting as R
from markout import results
from markout.evaluation.days import mean_ci
from markout.lob import itch, lobster, market
from markout.lob.fills import ALL_MODELS
from markout.lob.haircut import TOO_GOOD
from markout.lob.markouts import HORIZONS, order_markouts, sample_orders
from markout.paths import PROCESSED

NAME = "whole_exchange"
DIR = PROCESSED / "exchange"  # <YYYY-MM-DD>.{stocks,leans}.parquet and .json, written by `simulate`
TEN = ("AAPL", "AMZN", "GOOG", "INTC", "MSFT", "CSCO", "SIRI", "MU", "NFLX", "BKNG")  # the stocks of report 07
MIN_TRADES = 1000  # displayed trades while orders may rest: about one every 23 seconds
MIN_DAYS = 3  # eligible days a stock needs before its average counts
MIN_PRICE = 1.0  # below a dollar the tick is a hundredth of a cent, a different market


def simulate(path: Path) -> dict:
    """One raw day through `market.run`, into two tables. The ten stocks of report 07 are checked order by order."""
    day, t0 = str(itch.file_date(path)), time.perf_counter()
    r = market.run(itch.feed(path), trace=TEN)
    info = {"date": day, "source": path.name, **r.feed, "wall_seconds": time.perf_counter() - t0}
    info |= {"stocks": len(r.stocks), "orders": int(r.stocks["orders"].sum())}
    if lobster.available(TEN, day):
        info["check"] = against_batch(day, r.orders)
    DIR.mkdir(parents=True, exist_ok=True)
    r.stocks.to_parquet(DIR / f"{day}.stocks.parquet")
    r.leans.to_parquet(DIR / f"{day}.leans.parquet")
    (DIR / f"{day}.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def against_batch(day: str, traced: pd.DataFrame) -> dict:
    """The same orders in the batch engine of reports 02 and 07, which reads a converted day, not the raw feed."""
    out = {"outcomes": 0, "other_shares": 0, "other_times": 0, "other_markouts": 0, "largest_ticks": 0.0}
    for stock, got in traced.groupby("symbol"):
        d = lobster.load_day(str(stock), day)
        ref = order_markouts(d, sample_orders(d), models=ALL_MODELS, engine="cpp")
        ref = ref[ref["mid0"].notna()].sort_values(["decision_time", "side"], kind="stable")
        for m, r in ref.groupby("model"):
            if not np.array_equal(r["price"], got["price"]):
                raise ValueError(f"{stock} on {day}: the two engines placed different orders")
            when = np.isclose(r["fill_time"], got[f"last_fill_{m}"], rtol=0, atol=1.5e-9, equal_nan=True)
            a, b = r[[f"mk_{h:g}" for h in HORIZONS]].to_numpy(), got[[f"mk_{h:g}_{m}" for h in HORIZONS]].to_numpy()
            apart = np.where(np.isnan(a) & np.isnan(b), 0.0, np.abs(a - b))
            out["outcomes"] += len(r)
            out["other_shares"] += int((r["filled_qty"].to_numpy() != got[f"filled_{m}"].to_numpy()).sum())
            out["other_times"] += int((~when).sum())
            out["other_markouts"] += int((~(apart < 1e-6)).sum())
            out["largest_ticks"] = max(out["largest_ticks"], float(apart.max(initial=0.0)))
    return out


def days() -> list[str]:
    return sorted(p.stem for p in DIR.glob("????-??-??.json"))


def eligible(s: pd.DataFrame) -> pd.Series:
    """Stock-days with enough going on to measure anything, and an order size that is one round lot."""
    return (
        ~s["test"].astype(bool)
        & (s["round_lot"] == market.REPORTS.shares)
        & (s["price_usd"] >= MIN_PRICE)
        & (s["quoted"] >= 0.99)
        & (s["crossed"] <= 0.01)
        & (s["trades"] >= MIN_TRADES)
    )


def coverage(names: list[str]) -> float:
    """Share of the dollars traded against displayed orders, over all days, that falls on eligible stock-days."""
    inside = total = 0.0
    for day in names:
        s = pd.read_parquet(DIR / f"{day}.stocks.parquet")
        dollars = (s["traded"] * s["price_usd"]).where(~s["test"].astype(bool), 0.0).fillna(0.0)
        inside, total = inside + float(dollars[eligible(s)].sum()), total + float(dollars.sum())
    return inside / total


def panel(names: list[str]) -> pd.DataFrame:
    """The eligible stock-days, with the gap and what a backtest without order-by-order data knows about the stock."""
    frames = []
    for day in names:
        s = pd.read_parquet(DIR / f"{day}.stocks.parquet")
        frames.append(s[eligible(s)].assign(day=day))
    d = pd.concat(frames, ignore_index=True)
    d["half"] = d["spread_bps"] / 2
    d["touch"], d["fifo"], d["l2"] = (d[f"mk_10_{m}_bps"] for m in ("touch", "fifo", "l2"))
    d["gap_bps"] = d["touch"] - d["fifo"]
    d["gap"] = d["gap_bps"] / d["half"]  # in half-spreads: what a resting order hopes to earn
    d["trade_size"] = d["traded"] / d["trades"]
    d["queue_trades"] = d["typical_queue"] / d["trade_size"]  # how many average trades the queue is long
    d["cent_bps"] = 100 / d["price_usd"]
    return d


# ------------------------------------------------------------------------------------- the gap
QUEUES = (0, 1, 2, 4, 8, 16, np.inf)  # edges of the groups by queue length, in average trades
REBATES = tuple(k / 100 for k in range(36))  # cents a share; exchanges pay a resting order up to about 0.3


def by_stock(d: pd.DataFrame) -> pd.DataFrame:
    """One row per stock: averages over its eligible days, for stocks with at least MIN_DAYS of them."""
    g = d.groupby("symbol")
    fills = [f"p_fill_{m}" for m in ("touch", "fifo", "l2")]
    out = g[["touch", "fifo", "l2", "gap_bps", "half", "cent_bps", *fills]].mean()
    out["queue_trades"], out["days"] = g["queue_trades"].median(), g.size()
    out["etp"] = g["etp"].last() == "Y"
    out["gap"] = out["gap_bps"] / out["half"]
    return out[out["days"] >= MIN_DAYS]


def stock_table(d: pd.DataFrame) -> pd.DataFrame:
    """`by_stock` to look stocks up in, rounded; `queue_ci_bps` is half the width of the queue markout's 95% interval."""
    names = {"half": "half_spread_bps", "queue_trades": "queue_trades"}
    names |= {"p_fill_touch": "filled_touch", "p_fill_fifo": "filled_queue", "p_fill_l2": "filled_l2"}
    names |= {"touch": "touch_bps", "fifo": "queue_bps", "ci": "queue_ci_bps", "l2": "l2_bps"}
    s = by_stock(d)
    s["ci"] = [(c["hi"] - c["lo"]) / 2 for c in map(mean_ci, d.groupby("symbol")["fifo"].apply(list)[s.index])]
    s["etp"] = s["etp"].astype(int)
    out = s[["etp", "days", *names]].rename(columns=names).reset_index()
    return out.round({c: 1 if c == "queue_trades" else 3 for c in names.values()})


def daily(d: pd.DataFrame, value: Callable[[pd.DataFrame], float]) -> dict:
    """One number a day, averaged over the days."""
    return mean_ci([float(value(g)) for _, g in d.groupby("day")])


def per_dollar(d: pd.DataFrame, model: str) -> float:
    """The markout of a dollar filled, whichever stock it is in: large and busy stocks weigh more."""
    dollars = d[f"shares_{model}"] * d["orders"] * d["price_usd"]
    return float((dollars * d[model]).sum() / dollars.sum())


def describe(d: pd.DataFrame) -> dict:
    """How large the gap is, how common, and in which stocks."""
    s = by_stock(d)
    q = [0.05, 0.25, 0.5, 0.75, 0.95]
    groups = []
    for lo, hi in zip(QUEUES[:-1], QUEUES[1:]):
        g = s[(s["queue_trades"] >= lo) & (s["queue_trades"] < hi)]
        x = d[(d["queue_trades"] >= lo) & (d["queue_trades"] < hi)]
        if len(g) == 0:
            continue
        groups.append(
            {
                "from": lo,
                "to": None if np.isinf(hi) else hi,
                "stocks": len(g),
                "gap": g["gap"].quantile([0.25, 0.5, 0.75]).tolist(),
                "gap_companies": float(g.loc[~g["etp"], "gap"].median()),
                "companies": int((~g["etp"]).sum()),
                "gap_bps": float(g["gap_bps"].median()),
                "half": float(g["half"].median()),
                "touch": float(g["touch"].median()),
                "fifo": float(g["fifo"].median()),
                "share_positive": float((g["gap_bps"] > 0).mean()),
                "p_fill": {m: float(g[f"p_fill_{m}"].median()) for m in ("touch", "fifo", "l2")},
                "l2_error_pp": float(100 * (x["p_fill_l2"] - x["p_fill_fifo"]).abs().median()),
                "l2_error_bps": float((x["l2"] - x["fifo"]).abs().median()),
            }
        )
    return {
        "stock_days": len(d),
        "stocks": len(s),
        "eligible_a_day": [int(n) for n in d.groupby("day").size()],
        "share_positive": {
            "stock_days": float((d["gap_bps"] > 0).mean()),
            "stocks": float((s["gap_bps"] > 0).mean()),
            "daily": daily(d, lambda g: (g["gap_bps"] > 0).mean()),
        },
        "median_gap": {
            "bps": daily(d, lambda g: g["gap_bps"].median()),
            "half_spreads": daily(d, lambda g: g["gap"].median()),
        },
        "quantiles": {"q": q, **{c: s[c].quantile(q).tolist() for c in ("gap", "gap_bps", "touch", "fifo", "half")}},
        "rank_correlation": {
            "queue": float(s["gap"].corr(s["queue_trades"], method="spearman")),
            "queue, companies": float(s["gap"][~s["etp"]].corr(s["queue_trades"][~s["etp"]], method="spearman")),
            "spread": float(s["gap"].corr(s["half"], method="spearman")),
        },
        "per_dollar": {m: daily(d, partial(per_dollar, model=m)) for m in ("touch", "fifo", "l2")},
        "pays": {  # stocks in which the average fill gains, once a rebate of so many cents a share is added
            "rebate_cents": list(REBATES),
            **{m: [int((s[m] + r * s["cent_bps"] > 0).sum()) for r in REBATES] for m in ("touch", "l2", "fifo")},
        },
        "points": {k: [float(f"{v:.4g}") for v in s[k]] for k in ("queue_trades", "gap")}
        | {"etp": [int(v) for v in s["etp"]]},
        "by_queue": groups,
        "by_kind": {
            k: {
                "stocks": int(m.sum()),
                "gap": float(s.loc[m, "gap"].median()),
                "gap_bps": float(s.loc[m, "gap_bps"].median()),
            }
            for k, m in (("exchange-traded products", s["etp"]), ("companies", ~s["etp"]))
        },
        "the_ten": {
            t: {
                "gap": float(s.loc[t, "gap"]),
                "gap_bps": float(s.loc[t, "gap_bps"]),
                "rank": float((s["gap"] < s.loc[t, "gap"]).mean()),
                "queue_trades": float(s.loc[t, "queue_trades"]),
            }
            for t in TEN
            if t in s.index
        },
        "l2": {
            "error_pp": daily(d, lambda g: 100 * (g["p_fill_l2"] - g["p_fill_fifo"]).mean()),
            "abs_error_pp": daily(d, lambda g: 100 * (g["p_fill_l2"] - g["p_fill_fifo"]).abs().median()),
            "abs_error_pp_95": float(100 * (d["p_fill_l2"] - d["p_fill_fifo"]).abs().quantile(0.95)),
            "abs_error_bps": daily(d, lambda g: (g["l2"] - g["fifo"]).abs().median()),
            "agrees": daily(d, lambda g: 1 - (g["l2_only"] + g["fifo_only"]).mean()),
        },
    }


# ------------------------------------------------------------------------------------- decisions
def _held_out(d: pd.DataFrame, columns: list[str]) -> Iterator[tuple[str, pd.DataFrame, pd.DataFrame]]:
    """Every day in turn: its table, and the averages of the other days for stocks with at least MIN_DAYS of them."""
    keys = [c for c in ("symbol", "lean") if c in d.columns]
    for day, test in d.groupby("day"):
        g = d[d["day"] != day].groupby(keys)
        past = g[columns].mean()[g.size() >= MIN_DAYS]
        yield str(day), test.set_index(keys), past


def where_to_quote(d: pd.DataFrame, n: int = 100) -> dict:
    """The n stocks that looked best on the other days, by each fill model, traded in the queue on the day left out."""
    per: list[dict] = []
    s = by_stock(d)
    for day, test, past in _held_out(d, ["touch", "fifo", "l2"]):
        past = past[past.index.isin(test.index)]
        best = {m: past[m].nlargest(n).index for m in ("touch", "fifo", "l2")}
        per.append(
            {
                "day": day,
                "stocks": len(past),
                "all": float(test.loc[past.index, "fifo"].mean()),
                "promised": float(test.loc[best["touch"], "touch"].mean()),
                "earned": {m: float(test.loc[best[m], "fifo"].mean()) for m in best},
                "shared": len(best["touch"].intersection(best["fifo"])) / n,
                "half": {m: float(test.loc[best[m], "half"].median()) for m in best},
                "etp": {m: float((test.loc[best[m], "etp"] == "Y").mean()) for m in best},
            }
        )
    return {
        "n": n,
        "who": {  # what is on the two lists, on average over the days left out, and its first names over all days
            m: {
                "half": float(np.mean([p["half"][m] for p in per])),
                "etp": float(np.mean([p["etp"][m] for p in per])),
                "first": s[m].nlargest(5).index.tolist(),
            }
            for m in ("touch", "fifo")
        },
        "per_day": per,
        "all": mean_ci([p["all"] for p in per]),
        "promised": mean_ci([p["promised"] for p in per]),
        "earned": {m: mean_ci([p["earned"][m] for p in per]) for m in ("touch", "fifo", "l2")},
        "cost": mean_ci([p["earned"]["fifo"] - p["earned"]["touch"] for p in per]),
        "shared": mean_ci([p["shared"] for p in per]),
    }


def lean_panel(d: pd.DataFrame) -> pd.DataFrame:
    """The stock-days of the panel once more, their orders split by the lean of the book."""
    frames = []
    for day, g in d.groupby("day"):
        x = pd.read_parquet(DIR / f"{day}.leans.parquet")
        x = x[x["symbol"].isin(g["symbol"])]
        frames.append(x.assign(day=day, touch=x["mk_10_touch_bps"], fifo=x["mk_10_fifo_bps"]))
    return pd.concat(frames, ignore_index=True)


def own_doubt(leans: pd.DataFrame) -> dict:
    """How often the best lean changes between two halves of the days, by queue fills alone: the noise in the choice."""
    x = leans.set_index(["symbol", "lean", "day"])[["touch", "fifo"]].unstack("day").dropna()
    leaned = x.groupby("symbol").size()
    x = x[x.index.get_level_values("symbol").isin(leaned.index[leaned == len(market.LEANS)])].sort_index()
    n, k = x["fifo"].shape[1], len(market.LEANS)
    a = {m: x[m].to_numpy().reshape(-1, k, n) for m in ("touch", "fifo")}  # stocks x leans x days
    if n < 2 or not len(x):
        return {"stocks": 0, "queue_against_itself": None, "touch_against_queue": None}
    itself, other = [], []
    for some in combinations(range(n), n // 2):
        rest = [i for i in range(n) if i not in some]
        first, second = (a["fifo"][:, :, list(i)].mean(axis=2).argmax(axis=1) for i in (some, rest))
        itself.append((first != second).mean())
        other.append((first != a["touch"][:, :, list(some)].mean(axis=2).argmax(axis=1)).mean())
    return {
        "stocks": len(x) // k,
        "queue_against_itself": float(np.mean(itself)),
        "touch_against_queue": float(np.mean(other)),
    }


def when_to_quote(leans: pd.DataFrame) -> dict:
    """In every stock, the lean of the book that looked best on the other days, traded in the queue on the day left out."""
    per: list[dict] = []
    for day, test, past in _held_out(leans, ["touch", "fifo"]):
        seen = past.unstack("lean").dropna()  # stocks with fills under every lean on the other days
        best = {m: seen[m].idxmax(axis=1) for m in ("touch", "fifo")}
        got = {
            f"{m} by {how}": test[m].reindex(pd.MultiIndex.from_arrays([best[how].index, best[how]]))
            for how in best
            for m in ("touch", "fifo")
        }
        got = pd.DataFrame({k: v.to_numpy() for k, v in got.items()}, index=seen.index).dropna()
        differs = (best["touch"] != best["fifo"]).loc[got.index]
        per.append(
            {
                "day": day,
                "stocks": len(got),
                "differs": float(differs.mean()),
                "promised": float(got["touch by touch"].mean()),
                "earned": {how: float(got[f"fifo by {how}"].mean()) for how in best},
                "cost_where_different": float((got["fifo by fifo"] - got["fifo by touch"])[differs].mean()),
                "chosen": {how: best[how].value_counts(normalize=True).to_dict() for how in best},
            }
        )
    g = leans.groupby(["symbol", "lean"])[["touch", "fifo", "p_fill_touch", "p_fill_fifo", "orders"]].mean()
    middle = g.groupby("lean").median()
    return {
        "per_day": per,
        "differs": mean_ci([p["differs"] for p in per]),
        "promised": mean_ci([p["promised"] for p in per]),
        "earned": {how: mean_ci([p["earned"][how] for p in per]) for how in ("touch", "fifo")},
        "cost": mean_ci([p["earned"]["fifo"] - p["earned"]["touch"] for p in per]),
        "cost_where_different": mean_ci([p["cost_where_different"] for p in per]),
        "chosen": {
            how: {lean: float(np.mean([p["chosen"][how].get(lean, 0.0) for p in per])) for lean in market.LEANS}
            for how in ("touch", "fifo")
        },
        "by_lean": {lean: middle.loc[lean].to_dict() for lean in market.LEANS},
        "noise": own_doubt(leans),
    }


# ------------------------------------------------------------------------------------- the haircut
FIT_DAYS = 5  # the earlier days; the later ones only test
GUESS = 0.3  # of the half-spread: what the ten stocks of report 07 suggested, written down before this study ran
FORMS: dict[str, tuple[str, ...]] = {  # what the haircut may depend on, besides a constant: at most two things
    "flat": (),
    "queue": ("queue",),
    "spread": ("spread",),
    "fill rate": ("filled",),
    "touch markout": ("touch",),
    "queue + spread": ("queue", "spread"),
    "queue + fill rate": ("queue", "filled"),
    "queue + touch markout": ("queue", "touch"),
}


def known(d: pd.DataFrame) -> dict[str, np.ndarray]:
    """What a backtest with quotes and trades alone knows about a stock-day."""
    return {
        "queue": np.log2(1 + d["queue_trades"].to_numpy()),  # doublings of the queue, in average trades
        "spread": np.log2(np.maximum(d["spread_ticks"].to_numpy(), 1.0)),
        "filled": d["p_fill_touch"].to_numpy(),
        "touch": (d["touch"] / d["half"]).to_numpy(),
    }


def _design(d: pd.DataFrame, form: str) -> np.ndarray:
    x = known(d)
    return np.column_stack([np.ones(len(d)), *(x[k] for k in FORMS[form])])


def fit(d: pd.DataFrame, form: str) -> np.ndarray:
    """Least absolute deviations: the formula that half of the stock-days lie above."""
    x, y = _design(d, form), d["gap"].to_numpy()
    n, k = x.shape
    side = sparse.identity(n, format="csc")
    r = linprog(
        np.concatenate([np.zeros(k), np.ones(2 * n)]),
        A_eq=sparse.hstack([sparse.csc_matrix(x), side, -side]),
        b_eq=y,
        bounds=[(None, None)] * k + [(0, None)] * (2 * n),
        method="highs",
    )
    return r.x[:k]


def corrected(d: pd.DataFrame, form: str, c: np.ndarray) -> pd.Series:
    """The touch markout after the haircut, bps."""
    return d["touch"] - _design(d, form) @ c * d["half"]


def _hash(symbols: pd.Series) -> np.ndarray:
    """A number for every symbol that has nothing to do with the stock."""
    return np.array([int.from_bytes(hashlib.sha256(s.encode()).digest()[:4], "big") for s in symbols])


def halves(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The half the formula is fitted on (even stocks, earlier days) and the half it is tested on (odd stocks, later days)."""
    early = d["day"].isin(sorted(d["day"].unique())[:FIT_DAYS])
    odd = _hash(d["symbol"]) % 2 == 1
    return d[early & ~odd], d[~early & odd]


def cross_validate(d: pd.DataFrame, folds: int = 5) -> dict[str, np.ndarray]:
    """What each form leaves of the gap (half-spreads) on stocks it was not fitted on. Uses the fitting half only."""
    fold = _hash(d["symbol"]) // 2 % folds
    parts = [(d[fold != k], d[fold == k]) for k in range(folds)]
    return {
        form: np.concatenate([b["gap"].to_numpy() - _design(b, form) @ fit(a, form) for a, b in parts])
        for form in FORMS
    }


def _errors(d: pd.DataFrame, guess: pd.Series) -> dict:
    """How far a guess of the queue markout is off, on the stock-days of d."""
    e = guess - d["fifo"]
    units = (e / d["half"]).abs()
    fooled = (d["touch"] > 0) & (d["fifo"] <= 0)  # touch fills report a profit where the queue has none
    return {
        "median_half_spreads": float(units.median()),
        "daily": mean_ci([float(g.median()) for _, g in units.groupby(d["day"])]),
        "median_bps": float(e.abs().median()),
        "bias_bps": float(e.median()),
        "right_sign": float(((guess > 0) == (d["fifo"] > 0)).mean()),
        "false_profits_caught": float((guess[fooled] <= 0).mean()),
    }


def correction(d: pd.DataFrame, leans: pd.DataFrame) -> dict:
    """Fit on one half, test on the other, once."""
    train, test = halves(d)
    left = cross_validate(train)
    cv = {form: float(np.median(np.abs(e))) for form, e in left.items()}
    best = min(cv, key=cv.__getitem__)
    coef = {form: fit(train, form) for form in FORMS}
    guesses = {
        "touch": test["touch"],
        "a guess of 0.3": test["touch"] - GUESS * test["half"],
        **{form: corrected(test, form, coef[form]) for form in FORMS},
        "l2": test["l2"],
    }
    middle = {  # the median error of each guess, day by day
        name: ((g - test["fifo"]) / test["half"]).abs().groupby(test["day"]).median() for name, g in guesses.items()
    }
    low, high = np.quantile(left[best], [0.05, 0.95])

    def left_at(h: float) -> pd.Series:
        """What the formula leaves of the gap h seconds after the fill, in half-spreads."""
        touch, fifo = test[f"mk_{h:g}_touch_bps"], test[f"mk_{h:g}_fifo_bps"]
        return (touch - fifo) / test["half"] - _design(test.assign(touch=touch), best) @ coef[best]

    rest = left_at(10)
    bold, says_gain = test["touch"] > TOO_GOOD * test["half"], corrected(test, best, coef[best]) > 0
    kept = train["shares_fifo"] / train["shares_touch"]
    kept_test = test["shares_fifo"] / test["shares_touch"]
    seen = leans.merge(d[["symbol", "day", "half"]], on=["symbol", "day"])
    seen["gap"] = (seen["touch"] - seen["fifo"]) / seen["half"]
    by_lean = {}
    a, b = halves(seen.dropna(subset=["gap"]))
    for lean in market.LEANS:
        x, y = a.loc[a["lean"] == lean, "gap"], b.loc[b["lean"] == lean, "gap"]
        h = float(x.median())
        by_lean[lean] = {
            "haircut": h,
            "test_median": float(y.median()),
            "error": float((y - h).abs().median()),
            "error_uncorrected": float(y.abs().median()),
            "stock_days": [len(x), len(y)],
        }
    return {
        "fitted_on": {"stock_days": len(train), "stocks": int(train["symbol"].nunique())},
        "tested_on": {"stock_days": len(test), "stocks": int(test["symbol"].nunique())},
        "cross_validated": cv,
        "best_form": best,
        "coefficients": {form: c.tolist() for form, c in coef.items()},
        "test": {name: _errors(test, g) for name, g in guesses.items()},
        "test_gap": test["gap"].quantile([0.05, 0.25, 0.5, 0.75, 0.95]).tolist(),
        "best_against": {name: mean_ci((middle[best] - middle[name]).tolist()) for name in ("touch", "a guess of 0.3")},
        "range": {  # half-spreads around the formula that hold nine in ten stock-days of the fitting half
            "low": float(low),
            "high": float(high),
            "covers": float(((rest >= low) & (rest <= high)).mean()),
        },
        "by_horizon": {  # the same numbers 0.1 to 60 s after the fill
            f"{h:g}": {
                "median_half_spreads": float(left_at(h).abs().median()),
                "covers": float(((left_at(h) >= low) & (left_at(h) <= high)).mean()),
            }
            for h in HORIZONS
        },
        "too_good": {  # stock-days on which touch fills claim a large gain
            "above": TOO_GOOD,
            "stock_days": int(bold.sum()),
            "gap": float(test.loc[bold, "gap"].median()),
            "covers": float(((rest >= low) & (rest <= high))[bold].mean()),
            "below": float((rest > high)[bold].mean()),
            "says_gain": int(says_gain.sum()),
            "yet_loses": int((test["fifo"] < 0)[says_gain].sum()),
        },
        "kept": {
            "share": float(kept.median()),
            "test_median": float(kept_test.median()),
            "error": float((kept_test - kept.median()).abs().median()),
        },
        "by_lean": by_lean,
    }


def explain(d: pd.DataFrame) -> dict:
    """Where the gap comes from: fills the queue never gives, and the rest, which touch reports too early or too large."""

    def median(x: pd.Series) -> dict:  # of the stocks, day by day
        return mean_ci([float(g.median()) for _, g in x.groupby(d["day"])])

    made_up = d["touch_only_shares"] / d["shares_touch"]  # share of the touch model's filled shares
    phantom = d["mk_10_touch_only_bps"]
    real = (d["touch"] - made_up * phantom) / (1 - made_up)  # touch fills of the orders the queue fills as well
    return {
        "made_up": median(made_up),
        "never_traded": median(
            1 - d["shares_fifo"] / d["shares_touch"]
        ),  # with the orders the queue fills only in part
        "phantom": median(phantom / d["half"]),
        "queue": median(d["fifo"] / d["half"]),
        "from_made_up": median((d["touch"] - real) / d["half"]),
        "from_the_rest": median((real - d["fifo"]) / d["half"]),
        "by_horizon": {
            f"{h:g}": median((d[f"mk_{h:g}_touch_bps"] - d[f"mk_{h:g}_fifo_bps"]) / d["half"]) for h in HORIZONS
        },
    }


def study() -> dict:
    """Everything the report says, from the tables on disk."""
    names = days()
    d = panel(names)
    leans = lean_panel(d)
    feeds = [json.loads((DIR / f"{day}.json").read_text()) for day in names]
    return {
        "meta": {
            "days": names,
            "min_trades": MIN_TRADES,
            "min_price": MIN_PRICE,
            "min_days": MIN_DAYS,
            "listed": [f["stocks"] for f in feeds],
            "messages": sum(f["itch_messages"] for f in feeds),
            "orders": sum(f["orders"] for f in feeds),
            "eligible_orders": int(d["orders"].sum()),
            "eligible_dollars": coverage(names),
            "seconds": [f["wall_seconds"] for f in feeds],
            "checks": [f["check"] for f in feeds if "check" in f],
            "source": "NASDAQ TotalView-ITCH 5.0 sample days (emi.nasdaq.com/ITCH/Nasdaq ITCH/)",
        },
        "gap": describe(d),
        "why": explain(d),
        "where": where_to_quote(d),
        "when": when_to_quote(leans),
        "correction": correction(d, leans),
    }


# ------------------------------------------------------------------------------------- figures
def draw_gap(res: dict) -> Callable:
    p, ten, groups = res["gap"]["points"], res["gap"]["the_ten"], res["gap"]["by_queue"]
    x, y, etp = (np.array(p[k], dtype=float) for k in ("queue_trades", "gap", "etp"))
    top = 1.2

    def draw():
        fig, ax = mp.subplots(w=7.2, h=4.3)
        for k, name in enumerate(("companies", "exchange-traded products")):
            of = etp == k
            ax.plot(x[of], np.minimum(y[of], top), "o", ms=3.2, mew=0, alpha=0.5, color=mp.series(k), label=name)
        at = np.array([[t["queue_trades"], t["gap"]] for t in ten.values()]).reshape(-1, 2)
        ax.plot(*at.T, "o", ms=7, mfc="none", mec=mp.ink(), mew=1.3, label="the ten stocks of report 07")
        for k, g in enumerate(groups):
            ends = [max(g["from"], x.min()), g["to"] or x.max()]
            name = "median company, by queue length" if k == 0 else None
            ax.plot(ends, [g["gap_companies"]] * 2, color=mp.ink(), lw=2.2, label=name)
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}")
        ax.set_ylim(0, top * 1.03)
        ax.set_xlabel("queue at the best price, in average trades")
        ax.set_ylabel("touch − queue, in half-spreads")
        mp.legend(ax, loc="upper left", fontsize=8.5)
        beyond = int((y > top).sum())
        note = f"; {beyond} beyond {top:g} drawn at the edge" if beyond else ""
        mp.title(ax, "What touch fills add to a markout, stock by stock", f"{len(y):,} stocks, 10 s after a fill{note}")
        return fig

    return draw


def draw_pays(res: dict) -> Callable:
    p, n = res["gap"]["pays"], res["gap"]["stocks"]

    def draw():
        fig, ax = mp.subplots(w=7.2, h=3.7)
        for slot, m, name in ((0, "touch", "touch fills"), (3, "l2", "L2 estimate"), (1, "fifo", "in the queue")):
            y = 100 * np.array(p[m]) / n
            ax.plot(p["rebate_cents"], y, lw=2, color=mp.series(slot), label=name)
            mp.end_label(ax, p["rebate_cents"][-1], y[-1], f"{p[m][-1]:,} stocks")
        ax.set_xlim(0, p["rebate_cents"][-1] * 1.13)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("rebate for a resting order, cents a share")
        ax.set_ylabel(f"% of the {n:,} stocks")
        mp.legend(ax, loc="upper left")
        mp.title(ax, "Stocks in which the average fill gains", "Markout 10 s after the fill plus the rebate")
        return fig

    return draw


def draw_where(res: dict) -> Callable:
    per, n = res["where"]["per_day"], res["where"]["n"]

    def draw():
        fig, ax = mp.subplots(w=7.2, h=3.9)
        x = np.arange(len(per))
        promised, got = ([p[k] if k == "promised" else p[k]["touch"] for p in per] for k in ("promised", "earned"))
        ax.vlines(x, got, promised, color=mp.series(0), lw=1.3, alpha=0.6)
        ax.plot(x, promised, "o", ms=8, mfc=mp.surface(), mec=mp.series(0), label="picked with touch fills: promised")
        ax.plot(x, got, "o", ms=8, color=mp.series(0), label="picked with touch fills: earned in the queue")
        best, average = [p["earned"]["fifo"] for p in per], [p["all"] for p in per]
        ax.plot(x + 0.2, best, "o", ms=8, color=mp.series(1), label="picked with queue fills: earned in the queue")
        ax.plot(x, average, "_", ms=16, mew=2, mec=mp.ink("muted"), label="the average stock, in the queue", zorder=1)
        mp.zero_line(ax)
        ax.set_ylim(top=max([0.0, *promised]) + 1.9)  # room for the legend
        ax.set_xticks(x, [p["day"] for p in per], fontsize=8, rotation=30, ha="right")
        ax.set_ylabel("markout 10 s after a fill (bps)")
        mp.legend(ax, loc="upper left", ncols=2, fontsize=8.5)
        mp.title(ax, f"The {n} best stocks of the other days", "Each day in turn is left out of the choice")
        return fig

    return draw


LEFT = {  # what is compared on the untouched half
    "touch": "touch fills as they are",
    "a guess of 0.3": "minus 0.3 half-spreads",
    "touch markout": "the formula",
    "l2": "L2 estimate of the queue",
}


def draw_haircut(res: dict) -> Callable:
    t = res["correction"]["test"]
    y = [t[k]["median_half_spreads"] for k in LEFT]

    def draw():
        fig, ax = mp.subplots(w=7.2, h=2.7)
        mp.bars(ax, np.arange(len(y)), y, horizontal=True)
        for i, v in enumerate(y):
            ax.annotate(f"{v:.3f}", (v, i), xytext=(5, 0), textcoords="offset points", va="center", fontsize=9)
        ax.set_yticks(np.arange(len(y)), list(LEFT.values()))
        ax.invert_yaxis()
        ax.grid(False)
        ax.set_xlim(0, max(y) * 1.12)
        ax.set_xlabel("median distance from the queue's markout, in half-spreads")
        n = res["correction"]["tested_on"]
        what = f"{n['stock_days']:,} stock-days the formula has not seen"
        mp.title(ax, "How far off a backtest without order ids is", what)
        return fig

    return draw


def figures(res: dict) -> None:
    mp.render("l_gap", draw_gap(res))
    mp.render("l_pays", draw_pays(res))
    mp.render("l_where", draw_where(res))
    mp.render("l_haircut", draw_haircut(res))


# ------------------------------------------------------------------------------------- report
def _ci(c: dict, fmt: str = "{:+.2f}") -> str:
    text = fmt.format(c["mean"])
    return text if c.get("lo") is None else f"{text} [{fmt.format(c['lo'])}, {fmt.format(c['hi'])}]"


def _pct(c: dict) -> str:
    text = f"{100 * c['mean']:.0f}%"
    return text if c.get("lo") is None else f"{text} [{100 * c['lo']:.0f}, {100 * c['hi']:.0f}]"


def _predictions(res: dict) -> str:
    """What was written down before the study ran, next to what came out."""
    gap, where, when, fix = (res[k] for k in ("gap", "where", "when", "correction"))
    test, rank, noise = fix["test"], gap["rank_correlation"], when["noise"]
    groups = gap["by_queue"]
    rows = [
        {
            "I expected": "The gap is positive in at least 90% of the stocks.",
            "it came out": f"{100 * gap['share_positive']['stocks']:.0f}% of {gap['stocks']:,}",
            "": "yes",
        },
        {
            "I expected": "For the median stock it is 0.2 to 0.5 half-spreads.",
            "it came out": f"{gap['quantiles']['gap'][2]:.2f}",
            "": "yes",
        },
        {
            "I expected": "It grows with the queue, measured in average trades.",
            "it came out": f"rank correlation {rank['queue']:.2f}; companies alone go from {groups[0]['gap_companies']:.2f} "
            f"in the shortest queues to {groups[-1]['gap_companies']:.2f} in the longest",
            "": "only in long queues",
        },
        {
            "I expected": "A formula with at most three numbers, fitted on one half, at least halves the error on the other half.",
            "it came out": f"{test['touch']['median_half_spreads']:.3f} to "
            f"{test[fix['best_form']]['median_half_spreads']:.3f} half-spreads",
            "": "yes",
        },
        {
            "I expected": "It also beats taking off a flat 0.3 half-spreads.",
            "it came out": f"{test[fix['best_form']]['median_half_spreads']:.3f} against "
            f"{test['a guess of 0.3']['median_half_spreads']:.3f}; by day {_ci(fix['best_against']['a guess of 0.3'], '{:+.3f}')}",
            "": "cannot tell",
        },
        {
            "I expected": "Touch fills pick the wrong stocks to quote: the 100 best by touch and by queue share fewer than half "
            "of their names, and the first list earns less in the queue.",
            "it came out": f"{100 * where['shared']['mean']:.0f}% shared; {where['cost']['mean']:.2f} bps a fill less",
            "": "yes",
        },
        {
            "I expected": "Touch fills pick the wrong moments to quote in at least a quarter of the stocks.",
            "it came out": f"{100 * when['differs']['mean']:.0f}%, but the choice is mostly noise: with queue fills alone, two "
            f"halves of the days disagree in {100 * noise['queue_against_itself']:.0f}% of the stocks",
            "": "yes, but it means little",
        },
    ]
    return R.table(rows)


def _queue_table(res: dict) -> str:
    rows = []
    for g in res["gap"]["by_queue"]:
        to = f"to {g['to']:g}" if g["to"] else "and more"
        lo, mid, hi = g["gap"]
        rows.append(
            {
                "queue, in average trades": f"{g['from']:g} {to}",
                "stocks": f"{g['stocks']:,}",
                "half-spread (bps)": f"{g['half']:.2f}",
                "fill rate, touch / queue": f"{g['p_fill']['touch']:.2f} / {g['p_fill']['fifo']:.2f}",
                "touch mk10 (bps)": f"{g['touch']:+.2f}",
                "queue mk10 (bps)": f"{g['fifo']:+.2f}",
                "gap (bps)": f"{g['gap_bps']:+.2f}",
                "gap in half-spreads (middle half)": f"{mid:.2f} ({lo:.2f} to {hi:.2f})",
                "companies only": f"{g['gap_companies']:.2f}",
            }
        )
    return R.table(rows)


def _fix_table(res: dict) -> str:
    t, form = res["correction"]["test"], res["correction"]["best_form"]
    names = {
        "touch": "touch fills as they are",
        "a guess of 0.3": "minus 0.3 half-spreads",
        "flat": f"minus {res['correction']['coefficients']['flat'][0]:.2f} half-spreads (fitted)",
        form: "**the formula**",
        "l2": "L2 estimate of the queue",
    }
    return R.table(
        [
            {
                "estimate of the queue's markout": names[k],
                "median error (half-spreads)": f"{t[k]['median_half_spreads']:.3f}",
                "median error (bps)": f"{t[k]['median_bps']:.2f}",
                "median bias (bps)": f"{t[k]['bias_bps']:+.2f}",
                "touch-fill profits it unmasks": f"{100 * t[k]['false_profits_caught']:.0f}%",
            }
            for k in names
        ]
    )


def write(res: dict) -> str:
    meta, gap, why, where, when = (res[k] for k in ("meta", "gap", "why", "where", "when"))
    fix = res["correction"]
    n, half, listed = gap["stocks"], gap["median_gap"]["half_spreads"], meta["listed"]
    level, slope = fix["coefficients"]["touch markout"]
    test, best, bold = fix["test"], fix["best_form"], fix["too_good"]
    if best != "touch markout":
        raise ValueError(f"the text describes the form 'touch markout', but {best!r} was chosen")
    cut = 1 - test[best]["median_half_spreads"] / test["touch"]["median_half_spreads"]
    pays, at = gap["pays"], {c: k for k, c in enumerate(gap["pays"]["rebate_cents"])}
    who, ten, kinds = where["who"], gap["the_ten"], gap["by_kind"]
    ranks = sorted(t["rank"] for t in ten.values())
    odd = max(ten, key=lambda t: ten[t]["gap"])
    checks = {
        k: sum(c[k] for c in meta["checks"]) for k in ("outcomes", "other_shares", "other_times", "other_markouts")
    }
    leans, hidden = when["by_lean"], 1 - gap["per_dollar"]["touch"]["mean"] / gap["per_dollar"]["fifo"]["mean"]
    lines = [
        "# 11 · The whole exchange",
        "",
        f"*Generated by `python -m markout.lob.exchange` from {len(meta['days'])} NASDAQ ITCH sample days ({meta['days'][0]} to "
        f"{meta['days'][-1]}): {meta['messages'] / 1e9:.2f} billion messages, {min(listed):,} to {max(listed):,} securities "
        "a day.*",
        "",
        "## The question",
        "",
        "In [report 07](07_many_days.md) filling a resting order at the touch flattered it on 100 of 100 stock-days, but in ten "
        "stocks I had picked. Is that a property of the market or of my ten stocks? Does it lead to wrong decisions? And can "
        "someone without order ids correct for it?",
        "",
        f"**Answer.** It is in every stock. I placed {meta['orders'] / 1e6:.0f} million hypothetical orders in everything NASDAQ "
        f"traded on ten days. In all {n:,} stocks that were active enough to measure, touch fills report a better markout than the "
        f"order's place in the queue gives, by about a quarter of the half-spread (median {_ci(half, '{:.2f}')}). That leads to "
        f"wrong decisions. With a rebate of 0.2 cents a share, the average fill gains in {pays['touch'][at[0.2]]} stocks if it is "
        f"filled at the touch and in {pays['fifo'][at[0.2]]} if it waits in line. A simple formula removes most of the error: "
        f"**{1 - slope:.2f} × the touch markout minus {level:.2f} × the half-spread**. On stocks and days it had not seen, that "
        f"cuts the distance from the queue's markout by {100 * cut:.0f}%. Do not trust it where it still leaves a gain: there "
        f"the queue lost in {bold['yet_loses']} of {bold['says_gain']} cases.",
        "",
        "## The experiment",
        "",
        "The orders are those of reports 02 and 07: every five seconds 100 shares at the best bid and 100 at the best ask, resting "
        "for up to 60 s, marked to the mid 10 s after the fill. A new simulator (`markout.lob.market`, C++) reads the raw feed once "
        "and does this in every stock at the same time, under four fill models. It keeps each order's place in the line the "
        f"way report 07 does. {meta['orders']:,} orders took {min(meta['seconds']):.0f} to {max(meta['seconds']):.0f} s a day on "
        "a laptop with 8 GB of memory.",
        "",
        f"A stock-day counts if there is enough to measure: a price of at least ${meta['min_price']:.0f}, a round lot of 100 shares, "
        "a bid and an ask at 99% of the decision times, at most 1% of them crossed, and at least "
        f"{meta['min_trades']:,} displayed trades. These limits look at activity only, never at a result. {gap['stock_days']:,} "
        f"stock-days pass, {min(gap['eligible_a_day']):,} to {max(gap['eligible_a_day']):,} a day. They hold "
        f"{meta['eligible_orders'] / 1e6:.0f} million of the orders and {100 * meta['eligible_dollars']:.0f}% of the dollars that "
        "traded against displayed orders; the numbers below rest on them. Tables by stock use the "
        f"{n:,} stocks with at least {meta['min_days']} such days. Brackets are 95% intervals in which a day is one observation.",
        "",
        "I wrote my predictions down before I looked at any stock outside the ten of report 07:",
        "",
        _predictions(res),
        "",
        "The part on rebates and the split into companies and exchange-traded products came later. They describe, they do not test.",
        "",
        "## How large it is",
        "",
        mp.picture("l_gap", "The touch-minus-queue gap of every stock against the length of its queue"),
        "",
        _queue_table(res),
        "",
        f"Medians over the stocks of a group. The gap is positive on every one of the {gap['stock_days']:,} stock-days. In basis "
        f"points it runs from {gap['quantiles']['gap_bps'][0]:.2f} (5% of the stocks lie below) to "
        f"{gap['quantiles']['gap_bps'][4]:.2f} (5% above), because spreads differ that much. Measured in half-spreads it is "
        f"much more regular: {gap['quantiles']['gap'][1]:.2f} to {gap['quantiles']['gap'][3]:.2f} for the middle half of the stocks. "
        f"Two things move it. Exchange-traded products have a small one ({kinds['exchange-traded products']['gap']:.2f} for the "
        f"median of {kinds['exchange-traded products']['stocks']}, {kinds['companies']['gap']:.2f} for companies). And where the "
        "line is longer than about eight average trades, the gap of companies widens and spreads out.",
        "",
        "Every stock is in [the table behind this report](results/whole_exchange_stocks.csv), and "
        "[lab 3 on the site](https://tanaymihani.github.io/markout/#lab-stocks) looks them up.",
        "",
        f"The ten stocks of report 07 were a fair sample: nine of them rank between the {100 * ranks[0]:.0f}th and the "
        f"{100 * ranks[-2]:.0f}th percentile. The tenth, {odd}, "
        + ("has the largest gap of all." if ten[odd]["rank"] >= 1 - 1.5 / n else "is far out.")
        + f" Weighted by the dollars filled, a fill makes {_ci(gap['per_dollar']['touch'])} bps under touch fills and "
        f"{_ci(gap['per_dollar']['fifo'])} in the queue: touch hides {100 * hidden:.0f}% of the loss.",
        "",
        "## Where it comes from",
        "",
        f"{_pct(why['made_up'])} of the shares that touch fills report belong to orders that the queue never fills. (With the "
        f"orders it fills only in part, {_pct(why['never_traded'])} of the shares never trade.) The orders it never fills are the good ones: "
        f"ten seconds later they are up {why['phantom']['mean']:.2f} half-spreads, while what the queue gives "
        f"is down {-why['queue']['mean']:.2f}. The price touched, turned, and the order was still waiting. These invented fills "
        f"make up {why['from_made_up']['mean']:.2f} half-spreads of the gap. Another {why['from_the_rest']['mean']:.2f} "
        "comes from orders that fill both ways, but later or only in part in the queue, when the price is about to go "
        f"through them. (Medians, so they do not add up to {half['mean']:.2f} exactly.) It hardly matters when the fill is marked: "
        + R.join([f"{v['mean']:.2f} after {float(h):g} s" for h, v in why["by_horizon"].items()])
        + ".",
        "",
        "## Which stocks pay",
        "",
        mp.picture("l_pays", "Stocks in which the average fill gains, against the rebate, by fill model"),
        "",
        "Before rebates the average fill loses in the queue in every single stock. Touch fills find "
        f"{pays['touch'][0]} that pay. A rebate makes it worse, not better: at 0.2 cents a share, a common size, touch fills find "
        f"{pays['touch'][at[0.2]]} and the queue {pays['fifo'][at[0.2]]}; at 0.3 cents {pays['touch'][at[0.3]]} and "
        f"{pays['fifo'][at[0.3]]}. A stock screen built on touch fills is a list of stocks that do not pay.",
        "",
        "## Which stocks to quote",
        "",
        mp.picture(
            "l_where", "Markouts of the 100 best stocks, chosen by touch or by queue fills, on the day left out"
        ),
        "",
        f"Take the {where['n']} stocks with the best markout on nine days and trade them on the tenth, ten times over. Picked with "
        f"touch fills, they promise {_ci(where['promised'])} bps a fill and pay {_ci(where['earned']['touch'])} in the queue, "
        f"not much better than the average stock ({_ci(where['all'])}). Picked with queue fills they pay "
        f"{_ci(where['earned']['fifo'])}. The lists share {100 * where['shared']['mean']:.0f}% of their names. Over all ten days the "
        f"first one starts with {R.join(who['touch']['first'])}, the second with {R.join(who['fifo']['first'])}. The L2 estimate "
        f"picks as well as the queue itself ({_ci(where['earned']['l2'])}).",
        "",
        "## When to quote",
        "",
        "I also split the orders by how the displayed size leans: at least twice as many shares on our own side, at least twice as "
        "many on the other, or neither. Then every stock picks its best lean on nine days and trades it on the tenth. Touch and "
        f"queue fills pick different ones in {_pct(when['differs'])} of the stocks. But this signal says so "
        f"little that the choice is mostly noise: with queue fills alone, two halves of the days disagree in "
        f"{100 * when['noise']['queue_against_itself']:.0f}% of the {when['noise']['stocks']} stocks that count on all ten "
        f"days. The wrong choice costs {_ci(when['cost'], '{:.2f}')} bps a fill, very little. A signal that is worth something "
        "is a different matter: [report 10](10_labels.md) shows a model that learned from touch fills lose money on it.",
        "",
        "The gap itself does not depend on the lean. On the untouched half of the next section it is "
        + R.join([f"{fix['by_lean'][k]['test_median']:.2f}" for k in ("with", "even", "against")])
        + " half-spreads with the size on our side, balanced and on the other side, although the share of orders filled in the "
        f"queue goes from {leans['with']['p_fill_fifo']:.2f} to {leans['against']['p_fill_fifo']:.2f}.",
        "",
        "## A correction without order ids",
        "",
        f"The formula was fitted on half of the stocks and the {FIT_DAYS} earlier days ({fix['fitted_on']['stock_days']:,} "
        f"stock-days). Eight forms were compared there by cross-validation: a constant alone, or with one or two of the length of the "
        "queue, the spread in ticks, the touch fill rate and the touch markout. I looked at the other half of the stocks on the "
        f"later days ({fix['tested_on']['stock_days']:,} stock-days) once, with this result:",
        "",
        _fix_table(res),
        "",
        "The last column takes the stock-days on which touch fills report a gain and the queue a loss, and counts how often the "
        "estimate says loss as well.",
        "",
        mp.picture("l_haircut", "Median distance from the queue's markout for four estimates"),
        "",
        f"- **The formula:** markout in the queue = {1 - slope:.2f} × touch markout − {level:.2f} × half-spread, all in the same "
        "unit. `markout haircut --touch 0.5 --half-spread 3` does the arithmetic.",
        f"- **How sure it is:** nine in ten stock-days of the fitting half lie between {-fix['range']['high']:+.2f} and "
        f"{-fix['range']['low']:+.2f} half-spreads around it. On the untouched half {100 * fix['range']['covers']:.0f}% do. (I added "
        "this range after that one look; the formula stayed as it was.)",
        "- **Other horizons:** it was fitted 10 s after the fill and serves from 0.1 to 60 s as well. The median error on the "
        "untouched half is "
        + R.join([f"{v['median_half_spreads']:.3f} after {h} s" for h, v in fix["by_horizon"].items()])
        + f", and the range holds {100 * min(v['covers'] for v in fix['by_horizon'].values()):.0f}% to "
        f"{100 * max(v['covers'] for v in fix['by_horizon'].values()):.0f}% of the stock-days.",
        f"- **Where it breaks:** where touch fills claim more than {bold['above']:g} half-spreads of profit. On the "
        f"{bold['stock_days']} such stock-days of the untouched half the median gap is {bold['gap']:.2f} half-spreads instead of "
        f"{fix['test_gap'][2]:.2f}, and on {100 * bold['below']:.0f}% of them the queue paid less than the range allows. And where the formula still leaves a gain, the queue lost in {bold['yet_loses']} of "
        f"{bold['says_gain']} cases. So do not trust a gain that survives this correction. (I saw this only when I drew the "
        "stocks for the site, after the test.)",
        f"- **The rule of thumb:** take off 0.3 half-spreads. I had read that number off the ten stocks before I started, and the "
        f"fitted formula is only a little better ({_ci(fix['best_against']['a guess of 0.3'], '{:+.3f}')} half-spreads, not "
        "clearly different).",
        f"- **Shares:** of the shares touch fills report, the median stock keeps {100 * fix['kept']['share']:.0f}% in the queue "
        f"({100 * fix['kept']['test_median']:.0f}% on the untouched half).",
        "- **What it is not for:** single trades, and rules that choose their moments by a touch-fill backtest. Such a rule looks "
        "for the moments when touch fills are wrong, so its gap is larger than the average one.",
        "",
        f"If you have the depth at each price, use it. The L2 estimate comes {test[best]['median_half_spreads'] / test['l2']['median_half_spreads']:.0f} "
        f"times closer than the formula. This is the plain pro-rata rule. Across all stocks it overstates the fill rate "
        f"by {_ci(gap['l2']['error_pp'], '{:.2f}')} percentage points and is off by {gap['l2']['abs_error_bps']['mean']:.2f} bps in "
        "the markout of the median stock; [report 09](09_real_orders.md) has a better rule.",
        "",
        "## Is the new simulator right?",
        "",
        f"For the ten stocks of report 07 I compared it with the simulator used there, order by order: {checks['outcomes']:,} outcomes "
        f"on real days. {'All of them have' if checks['other_shares'] == 0 else str(checks['other_shares']) + ' do not have'} the "
        f"same filled shares. In {checks['other_times']} the last shares come at another moment, which moves "
        f"{checks['other_markouts']} markouts by at most {max(c['largest_ticks'] for c in meta['checks']):.2f} ticks. These are two "
        "GOOG orders on 2020-01-30. The raw feed shows a five-share order at their price that stands beyond the tenth price "
        "level, where the converted files of report 07 end, so there the new simulator is the more complete one. "
        "[Tests](../tests/test_lob_market.py) check both against the Python reference on random order streams, and "
        "`make sanitize` runs the C++ code on random and broken feeds under the address and undefined-behavior sanitizers.",
        "",
        "## Earlier work",
        "",
        "That touch fills flatter is common knowledge among practitioners. [DeLise (2024)](https://arxiv.org/abs/2407.16527) shows "
        "on Treasury futures that fills come together with prices moving against the order, and compares simple fill rules with a "
        "live simulator. [Lalor and Swishchuk (2024)](https://arxiv.org/abs/2409.12721) add such adverse fills to market-making "
        "simulations of four futures. [Albers and others (2025)](https://arxiv.org/abs/2502.18625) sent real orders to one Bitcoin "
        "market: the likelier a fill, the worse what follows. [Cheung and others (2026)](https://arxiv.org/abs/2612.12087) replay the "
        "queue in 12 NASDAQ stocks to predict bad fills. I found no earlier measurement of the gap across all stocks of an "
        "exchange, and no correction tested on stocks and days it had not seen, though I may have missed one.",
        "",
        "## Limitations",
        "",
        R.bullets(
            [
                "Ten sample days that NASDAQ chose, 2019 to 2021. The gap is not a constant of nature: on the untouched half, "
                f"with the later days, its median is {fix['test_gap'][2]:.2f} half-spreads, on the fitting half it was "
                f"{fix['coefficients']['flat'][0]:.2f}. Check the formula on a few days of your own if you can.",
                "NASDAQ's book only. The best price there can be worse than the best price anywhere, and queues and trades on "
                "other exchanges are not seen.",
                "The orders have no impact and do not see each other. Averages per fill are what this measures, not a profit that one "
                "trader could collect from all of them.",
                "Orders of 100 shares that join the best price and rest for a minute at most. Larger orders wait for more "
                "trades, and orders deeper in the book are a different business.",
                "An order is lost sight of when its price leaves the ten best levels, as in the other reports.",
            ]
        ),
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m markout.lob.exchange", description=__doc__.split("\n\n")[0])
    ap.add_argument("--simulate", nargs="*", metavar="FILE", help="run these raw ITCH files first (none named: all)")
    ap.add_argument("--from-results", action="store_true", help=f"rewrite the report from results/{NAME}.json")
    a = ap.parse_args(argv)
    if a.simulate is not None:
        if not market.available():
            raise SystemExit("build the C++ engine first: make cpp")
        paths = [Path(f) for f in a.simulate] or sorted(itch.ITCH_RAW.glob("*.gz"), key=itch.file_date)
        if not paths:
            raise SystemExit(f"no raw ITCH files in {itch.ITCH_RAW}: run `make itch` first")
        for path in paths:
            i = simulate(path)
            print(f"{i['date']}: {i['itch_messages']:,} messages, {i['orders']:,} orders, {i['wall_seconds']:.0f} s")
    if a.from_results:
        res = results.load(NAME)
        if res is None:
            raise SystemExit("no saved results: run `python -m markout.lob.exchange` first")
    else:
        if not days():
            raise SystemExit("no simulated days: run `python -m markout.lob.exchange --simulate` first")
        res = study()
        results.save(NAME, res)
        stock_table(panel(days())).to_csv(results.RESULTS / f"{NAME}_stocks.csv", index=False)
    figures(res)
    R.write("11_whole_exchange", write(res))
    print("wrote reports/11_whole_exchange.md")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
