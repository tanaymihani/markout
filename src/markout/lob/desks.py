"""Study 12: two jobs of a trading desk. What does an honest fill model change, the decision or only the expected bill?

Reports 02 to 11 judge fills. This one uses them for two things trading firms do all day, each on real NASDAQ days and
against the baselines that are used for it:

- a desk that has to trade: 100 shares to buy or to sell in every stock every minute, done within one minute or five, as
  cheaply as possible. The baselines cross the spread at once, rest and cross with what is left, follow the imbalance
  rule of a published study, or follow the best price;
- a desk that may stay away: a small market maker. The baseline quotes both sides of every stock all day. What there is
  to decide is which stocks to quote, and when to step aside.

Every choice is made stock by stock on the five earlier days, with one of the fill models doing the bill, and paid on the
five later days in the order's real place in the queue. How far that queue is from the truth is measured on orders that
existed (`real_bill`). A day is one observation (`evaluation.days`).

    python -m markout.lob.desks --simulate   # the raw feeds -> data/processed/desks/, 5 to 25 minutes a day
    python -m markout.lob.desks              # those tables  -> reports/12_trading_desks.md
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from markout import plotting as mp
from markout import reporting as R
from markout import results
from markout.evaluation.days import mean_ci
from markout.lob import exchange, execution, itch, lobster, maker, market
from markout.lob.execution import FIFTHS, LATENCY, Tactic, Work
from markout.lob.fills import ALL_MODELS, End
from markout.lob.fills import simulate as fill
from markout.lob.l2 import match_cancels
from markout.lob.maker import Policy, Shift
from markout.lob.real_orders import clones, joined_best
from markout.paths import PROCESSED

NAME = "trading_desks"
DIR = PROCESSED / "desks"  # <YYYY-MM-DD>.{npz,parquet,json}, written by `run_day`, and real_orders.parquet
EARLY = 5  # days on which every choice is made; the later ones only pay
MIN_DAYS = 3  # early days a stock needs before anything is chosen for it
TIE = 1e-9  # bills this close, as a share of the price, are the same: 0.00001 bps, far above rounding
TAKE, ADD = 0.30, 0.20  # cents a share: the most an exchange may charge for taking, a usual rebate for resting
TOP_ADD = 0.30  # what the largest traders get back
FEES = {"before fees": (0.0, 0.0), "after fees": (TAKE, ADD)}
TOUCH, QUEUE, THROUGH, L2 = (ALL_MODELS.index(m) for m in ("touch", "fifo", "through", "l2"))
MODELS = {"touch": TOUCH, "l2": L2, "fifo": QUEUE, "through": THROUGH}

WAITS = (60, 300)  # seconds: how long a job may take
LAGS = (0.0, LATENCY, 0.05, 0.5)  # seconds from a new best price to the order's move
# What a resting order does when the best price moves. An exchange moves a pegged order itself. One that only goes toward
# the market is moved by the desk, or by its broker, which takes time
PEG: dict[str, Any] = {"peg": True}
CHASE: dict[str, Any] = {"peg": True, "back": False, "lag": LATENCY}
MOVES: dict[str, dict[str, Any]] = {"post": {}, "peg": PEG, "chase": CHASE}
TACTICS = (
    Tactic(),
    *(Tactic(w, **how) for how in MOVES.values() for w in (10, 30, 60, 120, 300)),
    *(Tactic(w, thin=x) for w in WAITS for x in (0.1, 0.2, 0.3, 0.4)),
    *(Tactic(w, **how, thin=x) for how in (PEG, CHASE) for w in WAITS for x in (0.05, 0.1, 0.2, 0.3, 0.4)),
    *(Tactic(w, **how, tight=x) for how in (PEG, CHASE) for w in WAITS for x in (0.25, 0.5, 0.75)),
    *(Tactic(60, **how, thin=0.3, delay=d) for how in MOVES.values() for d in LAGS if d != LATENCY),
    *(Tactic(w, **{**how, "lag": g}) for how in (PEG, CHASE) for w in WAITS for g in LAGS if g != how.get("lag", 0.0)),
)
SIMPLE = ("cross", *MOVES)
EVERY = (*SIMPLE, "post thin", "peg thin", "chase thin", "peg tight", "chase tight")
MENUS = {  # what there is to choose from. The first round knew no order that also moves back, and none that follows and
    # crosses early; the second round added the latter
    "simple": SIMPLE,
    "first round, simple": ("cross", "post", "chase"),
    "first round": ("cross", "post", "chase", "post thin"),
    "second round": ("cross", "post", "chase", "post thin", "chase thin", "chase tight"),
    "tuned": EVERY,
}
GROUPS = {"all": (0.0, np.inf), "one tick": (0.0, 1.5), "1.5 to 5 ticks": (1.5, 5.0), "above 5 ticks": (5.0, np.inf)}
PAPER = ("BAC", "CSCO", "F", "GE", "INTC", "MSFT", "VZ", "WFC")  # the stocks of Maglaras, Moallemi and Wang (2022)
PAPER_CROSS = 0.508  # their table 8, in ticks; the rest of it in percent of that
PAPER_PAID = {"post": {60: 0.443, 300: 0.337}, "imbalance": {60: 0.317, 300: 0.194}, "network": {60: 0.279, 300: 0.172}}

ASIDE = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
POLICIES = (*(Policy(a) for a in ASIDE), Policy(limit=100), Policy(limit=2000), Policy(delay=0.0), Policy(delay=0.05))


# ------------------------------------------------------------------------------------- the runs
def _table(day: str) -> pd.DataFrame:
    path = exchange.DIR / f"{day}.stocks.parquet"
    if not path.exists():
        raise SystemExit(f"no table of the stocks of {day}: run `python -m markout.lob.exchange --simulate` first")
    return pd.read_parquet(path)


def followed(day: str) -> pd.DataFrame:
    """The stocks of a day. On an early one those that count in report 11 that day. On a later one those that counted on
    enough of the early days, however little they trade by then: nobody knows that in the morning."""
    s, early = _table(day), exchange.days()[:EARLY]
    if day in early or len(early) < EARLY:
        return s[exchange.eligible(s)].set_index("symbol")
    counted = pd.concat([t.loc[exchange.eligible(t), "symbol"] for t in map(_table, early)]).value_counts()
    return s[s["symbol"].isin(counted.index[counted >= MIN_DAYS])].set_index("symbol")


def run_day(path: Path) -> dict:
    """Both jobs on one raw day, in the stocks that are followed, into three small files."""
    day, t0 = str(itch.file_date(path)), time.perf_counter()
    s = followed(day)
    a = execution.run(itch.feed(path), Work(tactics=TACTICS), only=s.index.tolist())
    t1 = time.perf_counter()
    b = maker.run(itch.feed(path), Shift(policies=POLICIES), only=s.index.tolist())
    s = s.loc[a.stocks["symbol"]]
    stocks = a.stocks[["symbol", "etp", "jobs", "spoiled", "price_usd", "spread_ticks"]].assign(
        dollars=(s["traded"] * s["price_usd"]).fillna(0.0).to_numpy(),
        queue_trades=(s["typical_queue"] * s["trades"] / s["traded"]).to_numpy(),
    )
    info = {"date": day, "source": path.name, "stocks": len(stocks), "messages": int(a.feed["itch_messages"])}
    info |= {"jobs": int(a.jobs.sum()), "orders": int(b.orders.sum()), "shares": int(b.added.sum())}
    info |= {"seconds": [round(t1 - t0, 1), round(time.perf_counter() - t1, 1)]}
    info |= {"tactics": [str(t) for t in TACTICS], "policies": [str(p) for p in POLICIES]}
    DIR.mkdir(parents=True, exist_ok=True)
    tables: dict[str, Any] = {"jobs": a.jobs, "inverse_mid": a.inverse_mid}
    tables |= {"cost": a.cost.astype(np.float32), "got": a.got.astype(np.float32)}
    tables |= {k: getattr(b, k) for k in ("cash", "edge", "marked", "added", "taken", "orders")}
    np.savez_compressed(DIR / f"{day}.npz", **tables)
    stocks.to_parquet(DIR / f"{day}.parquet")
    (DIR / f"{day}.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def days() -> list[str]:
    return sorted(p.stem for p in DIR.glob("????-??-??.json"))


def load(names: list[str]) -> tuple[Jobs, Shifts, list[dict]]:
    """Every stock on every day, zeros (job 1) or NaN (job 2) where it did not count that day."""
    infos = [json.loads((DIR / f"{day}.json").read_text()) for day in names]
    plan = [str(t) for t in TACTICS], [str(p) for p in POLICIES]
    if any((i["tactics"], i["policies"]) != plan for i in infos):
        raise SystemExit("these days were run with other tactics: run `python -m markout.lob.desks --simulate` again")
    stocks = [pd.read_parquet(DIR / f"{day}.parquet") for day in names]
    symbols = np.unique(np.concatenate([s["symbol"].to_numpy(dtype=str) for s in stocks]))
    shape = len(names), len(symbols)
    jobs = {k: np.zeros((*shape, FIFTHS)) for k in ("jobs", "inverse_mid")}
    jobs |= {k: np.zeros((*shape, FIFTHS, len(TACTICS), len(ALL_MODELS)), np.float32) for k in ("cost", "got")}
    about = {k: np.full(shape, np.nan) for k in ("spread_ticks", "dollars", "queue_trades")}
    money = {k: np.full((*shape, len(POLICIES), len(ALL_MODELS)), np.nan) for k in ("cash", "added", "taken", "orders")}
    money |= {f"marked {h:g}": money["cash"].copy() for h in maker.MARKS}
    fund = np.zeros(len(symbols), bool)
    for d, (day, s) in enumerate(zip(names, stocks)):
        at = np.searchsorted(symbols, s["symbol"].to_numpy(dtype=str))
        fund[at] |= (s["etp"] == "Y").to_numpy()
        with np.load(DIR / f"{day}.npz") as z:
            for k in jobs:
                jobs[k][d, at] = z[k]
            for k in ("cash", "added", "taken", "orders"):
                money[k][d, at] = z[k]
            for h, horizon in enumerate(maker.MARKS):
                money[f"marked {horizon:g}"][d, at] = z["marked"][..., h]
        for k in about:
            about[k][d, at] = s[k]
    seen = np.isfinite(about["spread_ticks"])
    known = (seen[:EARLY].sum(axis=0) >= MIN_DAYS) & ~np.isin(symbols, exchange.TEN)
    jobs_done = Jobs(symbols, known, seen, *jobs.values(), *about.values())
    marked = {h: money.pop(f"marked {h:g}") for h in maker.MARKS}
    shifts = Shifts(symbols, known, seen, jobs_done.group("one tick"), fund, about["spread_ticks"], marked, **money)
    return jobs_done, shifts, infos


# ------------------------------------------------------------------------------------- job 1: a desk that has to trade
@dataclass(frozen=True)
class Jobs:
    """Sums over the jobs of a stock-day, split by the share of the best quotes that stood on the far side at the start."""

    symbols: np.ndarray
    known: np.ndarray  # [stock]: enough early days, and not one of the ten stocks the tactics were designed on
    seen: np.ndarray  # [day, stock]: it counted that day
    n: np.ndarray  # [day, stock, fifth]
    inverse_mid: np.ndarray  # [day, stock, fifth]
    # [day, stock, fifth, tactic, model], both over the mid at the start:
    cost: np.ndarray  # what a share cost against it
    got: np.ndarray  # the share of the order that was filled while it rested
    spread: np.ndarray  # [day, stock], in ticks
    dollars: np.ndarray  # [day, stock], traded against displayed orders
    queue: np.ndarray  # [day, stock]: its length at the best price, in average trades

    def bill(self, fees: str) -> np.ndarray:
        """`cost` with fees, which are cents a share while `cost` counts in 1/10,000 of a dollar over the mid."""
        take, add = (100 * x for x in FEES[fees])
        return self.cost.astype(float) + take * self.inverse_mid[..., None, None] - (take + add) * self.got

    def early(self, x: np.ndarray) -> np.ndarray:
        """The average of a [day, stock] table over the early days a stock counted on; NaN if there are none."""
        n = self.seen[:EARLY].sum(axis=0)
        return np.where(n > 0, np.nansum(x[:EARLY], axis=0) / np.maximum(n, 1), np.nan)

    def group(self, name: str) -> np.ndarray:
        lo, hi = GROUPS[name]
        spread = self.early(self.spread)
        return self.known & (spread > lo) & (spread <= hi)


def fixed(j: Jobs, tactic: Tactic) -> np.ndarray:
    return np.full((len(j.symbols), FIFTHS), TACTICS.index(tactic))


def within(wait: float, kinds: Iterable[str]) -> np.ndarray:
    """The numbers of the tactics of these kinds that are done in time."""

    def move(t: Tactic) -> str:
        return "post" if not t.peg else "peg" if t.back else "chase"

    def kind(t: Tactic) -> str:
        return "cross" if t.wait == 0 else move(t) + " thin" * (t.thin > 0) + " tight" * (t.tight > 0)

    def usual(t: Tactic) -> bool:  # and not one that is only there to see what a delay does
        return t.wait <= wait and t.delay == LATENCY and t.lag == MOVES[move(t)].get("lag", 0.0)

    return np.array([k for k, t in enumerate(TACTICS) if usual(t) and kind(t) in kinds])


def cheapest(j: Jobs, bill: np.ndarray, among: np.ndarray, model: int, by_fifth: bool = False) -> np.ndarray:
    """[stock, fifth]: the tactic with the lowest average bill on the early days, if this fill model does the bill.

    Tactics that did the same on those days are a tie, which goes to the one named first, the simplest."""
    c, n = bill[:EARLY][..., among, model], j.n[:EARLY]
    if by_fifth:
        average = c.sum(axis=0) / np.maximum(n.sum(axis=0), 1)[..., None]
    else:  # every day counts the same
        a_day = c.sum(axis=2) / np.maximum(n.sum(axis=2), 1)[..., None]
        average = (a_day.sum(axis=0) / np.maximum(j.seen[:EARLY].sum(axis=0), 1)[:, None])[:, None]
    least = average <= average.min(axis=-1, keepdims=True) + TIE
    return np.broadcast_to(among[least.argmax(axis=-1)], (len(j.symbols), FIFTHS))


def rules(j: Jobs, bill: np.ndarray, wait: int, model: int) -> dict[str, np.ndarray]:
    """What each way of working uses in every stock and fifth. The first four leave nothing to choose."""
    return {
        "cross": fixed(j, Tactic()),
        **{name: fixed(j, Tactic(wait, **how)) for name, how in MOVES.items()},
        "imbalance": cheapest(j, bill, within(wait, ("cross", "post")), model, by_fifth=True),
        **{name: cheapest(j, bill, within(wait, kinds), model) for name, kinds in MENUS.items()},
    }


def price(j: Jobs, bill: np.ndarray, rule: np.ndarray, model: int = QUEUE) -> np.ndarray:
    """[day, stock]: what a share cost under this rule, over its price. Zero where the stock did not count."""
    c = np.take_along_axis(bill[..., model], rule[None, :, :, None], axis=3)[..., 0]
    return c.sum(axis=2) / np.maximum(j.n.sum(axis=2), 1)


def versus_crossing(j: Jobs, bill: np.ndarray, rule: np.ndarray, stocks: np.ndarray, **how) -> list[float]:
    """Day by day, the cost under a rule in percent of what crossing at once costs in the same stocks.

    `model` does the bill (the queue), `on` says which days (the later ones), `weight` [day, stock] how much a stock
    counts (all the same)."""
    on, weight = how.get("on", slice(EARLY, None)), how.get("weight")
    w = j.seen[on] & stocks if weight is None else np.where(j.seen[on] & stocks, weight[on], 0.0)
    paid, base = price(j, bill, rule, how.get("model", QUEUE))[on], price(j, bill, fixed(j, Tactic()))[on]
    with np.errstate(invalid="ignore"):  # a group without stocks
        return (100 * (paid * w).sum(axis=1) / (base * w).sum(axis=1)).tolist()


def trade(j: Jobs) -> dict:
    """Everything the report says about the first job."""
    bills, early, late = {f: j.bill(f) for f in FEES}, slice(0, EARLY), slice(EARLY, None)
    groups = {g: j.group(g) for g in GROUPS}
    plain, one = bills["before fees"], groups["one tick"]
    parts = ("paid", "less", "chosen by", "bills", "filled", "lag", "activity", "paper", "queues")
    pairs = (("post", "peg"), ("post", "chase"), ("peg", "chase"), ("peg", "tuned"), ("chase", "tuned"))
    out: dict = {part: {} for part in parts}
    dollars = j.early(j.dollars)
    busiest = np.argsort(-np.where(groups["all"], dollars, -1.0), kind="stable")[: int(groups["all"].sum())]
    for wait in WAITS:
        w = str(wait)
        out["paid"][w], out["less"][w], out["chosen by"][w] = {}, {}, {}
        for fees, bill in bills.items():
            by, known = {m: rules(j, bill, wait, k) for m, k in MODELS.items()}, groups["all"]
            mine = by["fifo"]
            out["less"][w][fees] = {  # how many points the second way pays less than the first, day by day
                f"{a} - {b}": {g: mean_ci(_less_each(j, bill, mine[a], mine[b], s)) for g, s in groups.items()}
                for a, b in pairs
            }
            out["paid"][w][fees] = {
                r: {g: mean_ci(versus_crossing(j, bill, rule, s)) for g, s in groups.items()}
                | {"by dollars": mean_ci(versus_crossing(j, bill, rule, groups["all"], weight=j.dollars))}
                for r, rule in by["fifo"].items()
            }
            out["chosen by"][w][fees] = {
                m: {
                    menu: {
                        "promised": mean_ci(versus_crossing(j, bill, by[m][menu], known, on=early, model=k)),
                        "paid": mean_ci(versus_crossing(j, bill, by[m][menu], known)),
                        # in how many stocks it takes the same tactic as the queue, and in how many each simple one
                        "as the queue": int((by[m][menu] == by["fifo"][menu])[known, 0].sum()),
                        **{x: int(np.isin(by[m][menu][known, 0], within(wait, (x,))).sum()) for x in SIMPLE},
                    }
                    for menu in MENUS
                }
                for m, k in MODELS.items()
            }
        resting = {name: fixed(j, Tactic(wait, **how)) for name, how in MOVES.items()}
        out["bills"][w] = {
            r: {m: mean_ci(versus_crossing(j, plain, rule, groups["all"], model=k)) for m, k in MODELS.items()}
            for r, rule in resting.items()
        }
        inside = j.seen[late] & groups["all"]
        out["filled"][w] = {
            r: {m: mean_ci(_mean(price_of_got(j, rule, k)[late], inside)) for m, k in MODELS.items()}
            for r, rule in resting.items()
        }
        out["lag"][w] = {
            r: {
                f"{1000 * lag:g}": {
                    g: mean_ci(versus_crossing(j, plain, fixed(j, Tactic(wait, **{**MOVES[r], "lag": lag})), s))
                    for g, s in groups.items()
                }
                for lag in LAGS
            }
            for r in ("peg", "chase")
        }
        out["activity"][w] = [  # fifths of the stocks, by what traded in them on the early days
            {"stocks": len(k), "dollars": float(np.median(dollars[k]))}
            | {
                r: mean_ci(versus_crossing(j, plain, rule, np.isin(np.arange(len(dollars)), k)))
                for r, rule in resting.items()
            }
            for k in np.array_split(busiest, 5)
        ]
        tuned = rules(j, plain, wait, QUEUE)
        eight = np.isin(j.symbols, PAPER)
        everywhere = versus_crossing_each(j, plain, resting["post"])[:, eight]
        out["paper"][w] = {
            "stocks": j.symbols[eight].tolist(),
            "post, all days": float(np.nanmean(np.nanmean(everywhere, axis=0))),
            **{
                r: mean_ci(np.nanmean(versus_crossing_each(j, plain, rule)[late][:, eight], axis=1))
                for r, rule in tuned.items()
            },
        }
        length, touch = j.early(j.queue), rules(j, plain, wait, TOUCH)["tuned"]
        out["queues"][w] = [
            {
                "from": lo,
                "to": None if np.isinf(hi) else hi,
                "stocks": int((one & (length >= lo) & (length < hi)).sum()),
            }
            | _by_queue(j, plain, tuned, touch, one & (length >= lo) & (length < hi))
            for lo, hi in ((0, 4), (4, 8), (8, 16), (16, np.inf))
        ]
    out["speed"] = {
        r: {
            f"{1000 * d:g}": mean_ci(versus_crossing(j, plain, fixed(j, Tactic(60, **how, thin=0.3, delay=d)), one))
            for d in LAGS
        }
        for r, how in MOVES.items()
    }
    out["cross_bps"] = {
        g: mean_ci(1e4 * _mean(price(j, plain, fixed(j, Tactic()))[late], j.seen[late] & s)) for g, s in groups.items()
    }
    out["stocks"] = {g: int(s.sum()) for g, s in groups.items()}
    out["a day"] = {g: (j.seen[late] & s).sum(axis=1).tolist() for g, s in groups.items()}
    out["jobs"] = {"all": int(j.n.sum()), "test": int((j.n[late].sum(axis=2) * groups["all"]).sum())}
    return out


def _less_each(j: Jobs, bill: np.ndarray, a: np.ndarray, b: np.ndarray, stocks: np.ndarray) -> np.ndarray:
    return np.array(versus_crossing(j, bill, a, stocks)) - np.array(versus_crossing(j, bill, b, stocks))


def _mean(x: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """Day by day, the average over the stocks that are inside."""
    return np.where(inside, x, 0.0).sum(axis=1) / inside.sum(axis=1)


def price_of_got(j: Jobs, rule: np.ndarray, model: int) -> np.ndarray:
    """[day, stock]: the share of an order that was filled while it rested (jobs weighted by one over the mid)."""
    g = np.take_along_axis(j.got[..., model], rule[None, :, :, None], axis=3)[..., 0]
    return g.sum(axis=2) / np.where(j.seen, j.inverse_mid.sum(axis=2), 1.0)


def versus_crossing_each(j: Jobs, bill: np.ndarray, rule: np.ndarray) -> np.ndarray:
    """[day, stock]: the queue's cost under a rule in percent of crossing at once; NaN where the stock did not count."""
    base = price(j, bill, fixed(j, Tactic()))
    return 100 * price(j, bill, rule) / np.where(j.seen, base, np.nan)


def _by_queue(j: Jobs, bill: np.ndarray, tuned: dict, touch: np.ndarray, stocks: np.ndarray) -> dict:
    paid = {r: np.array(versus_crossing(j, bill, tuned[r], stocks)) for r in (*MOVES, "tuned")}
    by_touch = np.array(versus_crossing(j, bill, touch, stocks))
    return {r: mean_ci(x) for r, x in paid.items()} | {
        "saved by tuning": mean_ci(paid["chase"] - paid["tuned"]),
        "lost by touch": mean_ci(by_touch - paid["tuned"]),
    }


# ------------------------------------------------------------------------------------- the bill of orders that existed
REST = (5.0, 300.0)  # seconds: real orders that rested this long, about as long as those of the desk
SAMPLE = 4000  # orders a stock-day
BILLS = {  # how to work out what an order got: the fill model, and whether cancels are matched to the last addition
    "queue": ("fifo", False),
    "l2 matched": ("l2", True),
    "l2": ("l2", False),
    "touch": ("touch", False),
}


def real_bill(day: str, ticker: str) -> dict:
    """What orders that existed paid, next to what the fill models say they paid.

    They joined the best quote, rested, and were filled or pulled by their owners. What was not filled is charged at
    the other side's best price at that moment, as for the desk. A copy right in front of each goes through the models."""
    d = lobster.load_day(ticker, day)
    m, b = d.messages, d.book
    r = joined_best(d, REST[1])
    start = m.time[r["idx"].to_numpy()]
    work = Work()
    r = r[(r["life"] >= REST[0]) & (start >= work.first) & (start <= work.last)]
    out: dict = {"day": day, "ticker": ticker, "orders": len(r), "median_rest": float(r["life"].median())}
    r = r.sample(min(SAMPLE, len(r)), random_state=0).sort_index().reset_index(drop=True)
    i, end, side, at, size = (r[c].to_numpy() for c in ("idx", "end", "side", "price", "size"))
    bid, ask = b.bid_price[i - 1, 0], b.ask_price[i - 1, 0]  # before it came
    mid, half = 0.5 * (bid + ask), 0.5 * (ask - bid)
    far = np.where(side > 0, b.ask_price[end, 0], b.bid_price[end, 0])
    good = (np.abs(far) < lobster.DUMMY_ASK) & (half > 0)
    out |= {"sampled": int(good.sum()), "half": float(half[good].mean())}
    got = {"real": r["executed"].to_numpy() / size}
    copies, matched = clones(d, r), match_cancels(m, b)
    for name, (model, match) in BILLS.items():
        f = fill(m, b, copies, model, cancels=matched if match else None)
        got[name] = f.filled_qty / size
        if name == "queue":
            # what it misses because the files end at ten price levels, where it loses sight of an order
            missed = np.where(f.end_reason == End.LEVEL_EXIT, got["real"] - got[name], 0.0)
            out["queue, out of view"] = float((side * missed * (far - at))[good].mean())
    for name, g in got.items():
        out[name] = float((side * (g * at + (1 - g) * far - mid))[good].mean())
        out[f"{name} filled"] = float(g[good].mean())
    return out


def run_real_bills(workers: int = 2) -> pd.DataFrame:
    """`real_bill` for the ten stocks and ten days of report 09."""
    cells = [
        (day, ticker) for day in lobster.itch_days() for ticker in exchange.TEN if lobster.available((ticker,), day)
    ]
    if not cells:
        raise SystemExit("no converted days: run `make itch` first")
    with ProcessPoolExecutor(workers) as pool:
        out = pd.DataFrame(list(pool.map(real_bill, *zip(*cells))))
    DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(DIR / "real_orders.parquet")
    return out


def orders_that_existed(cells: pd.DataFrame) -> dict:
    """The bills in percent of crossing at once, and how far each model is from the real one, a day one observation."""
    names = ["real", *BILLS]
    share = cells[["day", "ticker"]].join(100 * cells[names].div(cells["half"], axis=0))
    a_day, by_stock = share.groupby("day")[names].mean(), share.groupby("ticker")[names].mean()
    ticks = (cells[names] / lobster.TICK).groupby(cells["ticker"]).mean()
    unseen = (100 * cells["queue, out of view"] / cells["half"]).groupby(cells["day"]).mean()
    return {
        "orders": int(cells["orders"].sum()),
        "sampled": int(cells["sampled"].sum()),
        "median_rest": float(cells["median_rest"].median()),
        "bill": {k: mean_ci(a_day[k]) for k in names},
        "off": {k: mean_ci(a_day[k] - a_day["real"]) for k in BILLS},
        "out of view": mean_ci(unseen),
        "filled": {k: float(cells[f"{k} filled"].mean()) for k in names},
        "by_stock": {t: by_stock.loc[t].to_dict() for t in by_stock.index},
        "ticks": {t: ticks.loc[t].to_dict() for t in ticks.index},
    }


# ------------------------------------------------------------------------------------- job 2: a desk that may stay away
@dataclass(frozen=True)
class Shifts:
    """What every policy did in every stock on every day: [day, stock, policy, model], NaN where the stock did not count."""

    symbols: np.ndarray
    known: np.ndarray  # as in `Jobs`
    seen: np.ndarray
    one_tick: np.ndarray  # [stock]
    fund: np.ndarray  # [stock]: an exchange-traded product
    spread: np.ndarray  # [day, stock], in ticks
    marked: dict[float, np.ndarray]  # what the fills earned against the mid so many seconds later, dollars
    cash: np.ndarray  # the profit once the position is closed at the end of the day, before fees
    added: np.ndarray  # shares traded by resting orders
    taken: np.ndarray  # shares traded to close the position
    orders: np.ndarray

    def realised(self, add: float) -> np.ndarray:
        """The day's profit in dollars after fees. `add`: cents a share back for resting orders."""
        return self.cash + (add * self.added - TAKE * self.taken) / 100

    def expected(self, add: float) -> np.ndarray:
        """The same without the luck of holding a position for hours: every fill counts as it stands a minute later, and
        what is closed at the end pays half the spread and the fee."""
        half = self.spread[..., None, None] * lobster.TICK / 1e4 / 2
        return self.marked[maker.MARKS[-1]] + add * self.added / 100 - self.taken * (TAKE / 100 + half)


def average(x: np.ndarray, on: Iterable[int] = range(EARLY)) -> np.ndarray:
    """The average of a [day, stock, ...] table over those of these days on which a stock counted; NaN if there are none."""
    x = x[list(on)]
    there = np.isfinite(x)
    return np.where(there, x, 0.0).sum(axis=0) / np.where(there.any(axis=0), there.sum(axis=0), np.nan)


def quotes(
    s: Shifts, expected: np.ndarray, model: int, policies: int, on: Iterable[int] = range(EARLY)
) -> tuple[np.ndarray, np.ndarray]:
    """Which stocks to quote, and with which of the first so many policies: where this fill model saw a gain on these
    days, and with the policy that gained most there."""
    seen = np.nan_to_num(average(expected[:, :, :policies, model], on), nan=-np.inf)
    return s.known & (seen.max(axis=1) > 0), seen.argmax(axis=1)


def takings(x: np.ndarray, stocks: np.ndarray, policy: np.ndarray, model: int, on: slice) -> np.ndarray:
    """Day by day, the sum of a [day, stock, policy, model] table over these stocks, each with its policy."""
    mine = x[on][:, np.arange(len(policy)), policy, model]
    return np.where(np.isfinite(mine) & stocks, mine, 0.0).sum(axis=1)


def left_out(s: Shifts, expected: np.ndarray, model: int, policies: int) -> dict:
    """What a desk can find out before it risks anything: it chooses on four of the early days and bills the fifth."""
    bills: dict[str, list[float]] = {"own": [], "queue": []}
    for d in range(EARLY):
        of, policy = quotes(s, expected, model, policies, [k for k in range(EARLY) if k != d])
        for name, m in (("own", model), ("queue", QUEUE)):
            bills[name] += takings(expected, of, policy, m, slice(d, d + 1)).tolist()
    return {name: mean_ci(x) for name, x in bills.items()}


def manners(s: Shifts, expected: np.ndarray, of: np.ndarray) -> dict:
    """For a maker that has to quote these stocks: each with the policy that is best a share on the early days, by one of
    the fill models. Cents a share, in the queue on the later days, next to a maker that is always there.

    A stock counts as much as that one trades there, whatever the policy. Otherwise a policy that trades less in some stocks
    than in others would look good or bad for that alone."""
    gain, shares, k = average(expected), average(s.added), np.arange(len(of))
    earned, traded = (x[EARLY:, :, :, QUEUE] for x in (expected, s.added))  # [later day, stock, policy]
    weight = np.where(of & np.isfinite(traded[:, :, 0]), traded[:, :, 0], 0.0)

    def compare(policy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Day by day, over the stocks in which both of them traded: with this policy, and always there."""
        a, b = ((earned[:, k, x], traded[:, k, x]) for x in (policy, np.zeros(len(of), int)))
        w = np.where((np.nan_to_num(a[1]) > 0) & (weight > 0), weight, 0.0)
        a_share = (np.where(w > 0, 100 * e / np.where(w > 0, n, 1.0), 0.0) for e, n in (a, b))
        return tuple((w * x).sum(axis=1) / w.sum(axis=1) for x in a_share)

    out: dict = {"always": {"paid": mean_ci(compare(np.zeros(len(of), int))[1])}}
    for m, i in MODELS.items():
        with np.errstate(invalid="ignore", divide="ignore"):  # a policy that never traded
            a_share = gain[:, : len(ASIDE), i] / shares[:, : len(ASIDE), i]
        policy = np.nan_to_num(a_share, nan=-np.inf).argmax(axis=1)
        paid, always = compare(policy)
        out[m] = {"paid": mean_ci(paid), "against always": mean_ci(paid - always)}
        out[m]["stays"] = float((policy[of] == 0).mean())  # the share of stocks in which it is always there
    return out


def make(s: Shifts) -> dict:
    """Everything the report says about the second job, for a usual rebate and for the best one."""
    return {f"{add:.2f}": _make(s, add) for add in (ADD, TOP_ADD)}


def _make(s: Shifts, add: float) -> dict:
    early, late, aside = slice(0, EARLY), slice(EARLY, None), len(ASIDE)
    expected, realised = s.expected(add), s.realised(add)
    mean, later = average(expected), average(expected, range(EARLY, len(expected)))
    groups = {"all": s.known, "one tick": s.known & s.one_tick}
    out: dict = {"stocks": int(s.known.sum()), "one tick": int(groups["one tick"].sum()), "lists": {}}
    out["gains"] = {  # in how many stocks a maker gains that is always there, and one with the best policy for each
        m: {
            "always": int((mean[s.known, 0, k] > 0).sum()),
            "always, later days": int((later[s.known, 0, k] > 0).sum()),
            "always, both": int(((mean[s.known, 0, k] > 0) & (later[s.known, 0, k] > 0)).sum()),
            "best": int((mean[s.known, :aside, k].max(axis=1) > 0).sum()),
        }
        for m, k in MODELS.items()
    }
    out["manners"] = {g: manners(s, expected, of) for g, of in groups.items()}
    out["by policy"] = {  # cents a share over all shares traded, on all ten days
        g: {
            str(p): {
                m: mean_ci(
                    100
                    * takings(expected, of, np.full(len(of), i), k, slice(None))
                    / takings(s.added, of, np.full(len(of), i), k, slice(None))
                )
                for m, k in MODELS.items()
            }
            for i, p in enumerate(POLICIES)
        }
        for g, of in groups.items()
    }
    lists: dict = {"everywhere": (s.known, np.zeros(len(s.symbols), int), QUEUE)}
    for m, k in MODELS.items():
        lists[f"{m}, stocks"] = (*quotes(s, expected, k, 1), k)  # it only chooses where to quote
        lists[f"{m}, both"] = (*quotes(s, expected, k, aside), k)  # and when to step aside
    for name, (of, policy, k) in lists.items():
        traded, paid = (takings(x, of, policy, QUEUE, late) for x in (s.added, expected))
        out["lists"][name] = {
            "stocks": int(of.sum()),
            "funds": int((of & s.fund).sum()),
            "a day": float((s.seen[late] & of).sum(axis=1).mean()),
            "promised": mean_ci(takings(expected, of, policy, k, early)),
            "said later": mean_ci(takings(expected, of, policy, k, late)),
            "paid": mean_ci(paid),
            "paid each day": paid.tolist(),
            "realised": mean_ci(takings(realised, of, policy, QUEUE, late)),
            "cents": mean_ci(100 * paid / np.where(traded > 0, traded, np.nan)),
            "policies": {str(POLICIES[i]): int((policy[of] == i).sum()) for i in range(aside)},
            "first": s.symbols[of][np.argsort(-mean[of, policy[of], k])][:8].tolist(),
        }
        if name != "everywhere":
            out["lists"][name]["left out"] = left_out(s, expected, k, aside if name.endswith("both") else 1)
    return out


# ------------------------------------------------------------------------------------- figures
WAYS = {
    "cross": "cross at once",
    "post": "rest, then cross",
    "imbalance": "imbalance rule",
    "peg": "follow both ways",
    "chase": "follow one way",
    "tuned": "tuned for each stock",
}
CALLED = {"touch": "touch fills", "l2": "L2 estimate", "fifo": "in the queue", "through": "trade-through"}
WITH = {"touch": "touch fills", "l2": "the L2 estimate", "fifo": "the queue", "through": "trade-through"}
SLOTS = {"touch": 0, "l2": 3, "fifo": 1, "through": 2}  # the colors the other reports give them


def draw_tactics(res: dict) -> Callable:
    paid, rows = res["trade"]["paid"], [r for r in WAYS if r != "cross"]

    def draw():
        fig, axes = mp.subplots(1, len(WAITS), w=7.2, h=3.4, sharey=True)
        for ax, wait in zip(axes, WAITS):
            for fees, face, shift in (("before fees", mp.series(1), -0.15), ("after fees", mp.surface(), 0.15)):
                c, y = [paid[str(wait)][fees][r]["all"] for r in rows], np.arange(len(rows)) + shift
                x = [v["mean"] for v in c]
                ax.hlines(y, [v["lo"] for v in c], [v["hi"] for v in c], color=mp.series(1), lw=1.3, alpha=0.6)
                ax.plot(x, y, "o", ms=8, mfc=face, mec=mp.series(1), label=fees)
                for v, h, a in zip(c, y, x):
                    ax.annotate(
                        f"{a:.1f}", (v["hi"], h), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8.5
                    )
            ax.axvline(100, color=mp.ink("muted"), lw=1.2, zorder=1)
            ax.set_xlim(30, 104)
            ax.grid(axis="x")
            ax.grid(visible=False, axis="y")
            ax.set_xlabel("% of the cost of crossing at once")
            mp.title(ax, f"Done within {wait} s" if wait < 120 else f"Done within {wait // 60} minutes")
        axes[0].set_yticks(np.arange(len(rows)), [WAYS[r] for r in rows])
        axes[0].invert_yaxis()
        mp.legend(axes[0], loc="lower left", fontsize=8.5)
        return fig

    return draw


def draw_bills(res: dict) -> Callable:
    bills = res["trade"]["bills"]
    rows = [(f"{WAYS[r]}, {w} s", bills[w][r]) for w in bills for r in MOVES]

    def draw():
        fig, ax = mp.subplots(w=7.2, h=3.6)
        y = np.arange(len(rows))
        ends = [[f([c["mean"] for c in b.values()]) for _, b in rows] for f in (min, max)]
        ax.hlines(y, *ends, color=mp.baseline_color(), lw=1.5, zorder=1)
        for m, name in CALLED.items():
            x, small = [b[m]["mean"] for _, b in rows], m == "l2"  # it lies next to the queue
            ax.plot(x, y, "o", ms=6 if small else 10, color=mp.series(SLOTS[m]), label=name, zorder=4 if small else 3)
        ax.set_yticks(y, [name for name, _ in rows])
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_xlim(20, 100)
        ax.grid(axis="x")
        ax.grid(visible=False, axis="y")
        ax.set_xlabel("% of the cost of crossing at once")
        ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.24), ncols=4, fontsize=8.5)
        mp.title(ax, "The same orders on the same days, billed by four fill models")
        return fig

    return draw


def draw_real(res: dict) -> Callable:
    by = res["orders"]["by_stock"]
    names = sorted(by, key=lambda t: by[t]["real"])

    def draw():
        fig, ax = mp.subplots(w=7.2, h=3.6)
        y = np.arange(len(names))
        for m, key in (("touch", "touch"), ("fifo", "queue")):
            ax.plot([by[t][key] for t in names], y, "o", ms=8, color=mp.series(SLOTS[m]), label=CALLED[m])
        real = [by[t]["real"] for t in names]
        ax.plot(real, y, "o", ms=12, mfc="none", mec=mp.ink(), mew=1.3, label="what the real order paid")
        ax.set_yticks(y, names)
        ax.grid(axis="x")
        ax.grid(visible=False, axis="y")
        ax.set_xlabel("% of the cost of crossing at once")
        mp.legend(ax, loc="lower right", fontsize=8.5)
        mp.title(
            ax,
            "Orders that existed",
            "What was still open when its owner pulled it is charged at the other side's price",
        )
        return fig

    return draw


def draw_maker(res: dict) -> Callable:
    lists = {add: x["lists"] for add, x in res["make"].items()}

    def draw():
        fig, axes = mp.subplots(1, len(lists), w=7.2, h=2.9, sharey=True)
        y = np.arange(len(CALLED))
        for ax, (add, by) in zip(axes, lists.items()):
            for k, m in enumerate(CALLED):
                x = by[f"{m}, both"]
                promised, paid = (x[c]["mean"] / 1000 for c in ("promised", "paid"))
                ax.hlines(k, paid, promised, color=mp.series(SLOTS[m]), lw=1.5, alpha=0.6)
                ax.plot(promised, k, "o", ms=8, mfc=mp.surface(), mec=mp.series(SLOTS[m]))
                ax.plot(paid, k, "o", ms=8, color=mp.series(SLOTS[m]))
                ax.annotate(
                    f"{x['stocks']} stocks",
                    (promised, k),
                    xytext=(8, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=8.5,
                )
            ax.axvline(0, color=mp.ink("muted"), lw=1.2, zorder=1)
            ax.set_xlim(-75, 95)
            ax.grid(axis="x")
            ax.grid(visible=False, axis="y")
            ax.set_xlabel("thousand dollars a day")
            mp.title(ax, f"{float(add):.2f} cents back for a resting share")
        axes[0].set_yticks(y, [f"chosen with {name}" for name in WITH.values()])
        axes[0].set_ylim(len(CALLED) - 0.5, -0.5)
        for face, label in ((mp.surface(), "promised, early days"), (mp.ink("muted"), "paid in the queue, later days")):
            axes[1].plot([], [], "o", ms=8, mfc=face, mec=mp.ink("muted"), label=label)
        fig.legend(*axes[1].get_legend_handles_labels(), loc="outside lower center", ncols=2, fontsize=8.5)
        return fig

    return draw


def draw_aside(res: dict) -> Callable:
    x = res["make"][f"{ADD:.2f}"]
    by, n = x["by policy"]["one tick"], x["one tick"]

    def draw():
        fig, ax = mp.subplots(w=7.2, h=3.4)
        for m, name in CALLED.items():
            y = [by[str(Policy(a))][m]["mean"] for a in ASIDE]
            ax.plot([100 * a for a in ASIDE], y, lw=2, color=mp.series(SLOTS[m]), label=name)
        mp.zero_line(ax)
        ax.set_xticks([100 * a for a in ASIDE], ["always there", *(f"{100 * a:.0f}%" for a in ASIDE[1:])])
        ax.set_xlabel("leaves a side that shows less than this share of the best quotes")
        ax.set_ylabel("cents a share, rebate included")
        mp.legend(ax, loc="lower left", ncols=2)
        mp.title(ax, "Does it help to step aside?", f"{n} stocks with a spread of about one tick, all ten days")
        return fig

    return draw


def figures(res: dict) -> None:
    mp.render("m_tactics", draw_tactics(res))
    mp.render("m_bills", draw_bills(res))
    mp.render("m_real", draw_real(res))
    mp.render("m_maker", draw_maker(res))
    mp.render("m_aside", draw_aside(res))


# ------------------------------------------------------------------------------------- report
def study() -> dict:
    """Everything the report says, from the tables on disk."""
    names = days()
    jobs, shifts, infos = load(names)
    return {
        "meta": {
            "days": names,
            "early": names[:EARLY],
            "late": names[EARLY:],
            "messages": sum(i["messages"] for i in infos),
            "jobs": sum(i["jobs"] for i in infos),
            "seconds": [i["seconds"] for i in infos],
            "tactics": {str(w): len(within(w, EVERY)) for w in WAITS},
            "policies": len(ASIDE),
            "source": "NASDAQ TotalView-ITCH 5.0 sample days (emi.nasdaq.com/ITCH/Nasdaq ITCH/)",
        },
        "trade": trade(jobs),
        "make": make(shifts),
        "orders": orders_that_existed(pd.read_parquet(DIR / "real_orders.parquet")),
    }


def _ci(c: dict, fmt: str = "{:.1f}") -> str:
    text = fmt.format(c["mean"])
    return text if c.get("lo") is None else f"{text} [{fmt.format(c['lo'])}, {fmt.format(c['hi'])}]"


def _less(a: dict, b: dict) -> str:
    """By how much b is below a, without a minus in front of a zero."""
    return f"{round(a['mean'] - b['mean'], 1) + 0.0:.1f}"


def _usd(c: dict) -> str:
    text = R.usd(c["mean"])
    return text if c.get("lo") is None else f"{text} [{R.usd(c['lo'])}, {R.usd(c['hi'])}]"


def _paid_table(t: dict) -> str:
    head = {f"{w} s{', after fees' * (f == 'after fees')}": (str(w), f) for w in WAITS for f in FEES}
    rows = [
        {"% of crossing at once": WAYS[r]} | {h: _ci(t["paid"][w][f][r]["all"]) for h, (w, f) in head.items()}
        for r in WAYS
        if r != "cross"
    ]
    return R.table(rows)


def _group_table(t: dict) -> str:
    before, after = (t["paid"]["60"][f] for f in FEES)
    return R.table(
        [
            {
                "spread": {"one tick": "about one tick"}.get(g, g),
                "stocks": f"{t['stocks'][g]:,}",
                "crossing costs (bps)": f"{t['cross_bps'][g]['mean']:.1f}",
                **{WAYS[r]: f"{before[r][g]['mean']:.1f}" for r in MOVES},
                "tuned": f"{before['tuned'][g]['mean']:.1f}",
                f"{WAYS['chase']}, after fees": f"{after['chase'][g]['mean']:.1f}",
                "tuned, after fees": f"{after['tuned'][g]['mean']:.1f}",
            }
            for g in GROUPS
            if g != "all"
        ]
    )


def _activity_table(t: dict) -> str:
    fifths = zip(*(t["activity"][str(w)] for w in WAITS))
    return R.table(
        [
            {"stocks": f"{a['stocks']}", "trade a day (median)": f"${a['dollars'] / 1e6:.0f} million"}
            | {f"{WAYS[r]}, {w} s": f"{x[r]['mean']:.1f}" for w, x in zip(WAITS, (a, b)) for r in MOVES}
            for a, b in fifths
        ]
    )


def _speed_table(t: dict) -> str:
    rows = [("0", "at once"), ("5", "5 ms"), ("50", "50 ms"), ("500", "half a second")]
    return R.table(
        [
            {"delay": name}
            | {
                f"{WAYS[r]}, {w} s": f"{t['lag'][w][r][ms]['all']['mean']:.1f}"
                for w in t["lag"]
                for r in ("peg", "chase")
            }
            | {"crossing early, 60 s, one-tick stocks": f"{t['speed']['peg'][ms]['mean']:.1f}"}
            for ms, name in rows
        ]
    )


def _choice_table(t: dict) -> str:
    """What a desk picks from the plain ways with each fill model, and what comes of it."""
    by = {w: t["chosen by"][str(w)]["before fees"] for w in WAITS}
    return R.table(
        [
            {"chosen with": name}
            | {
                f"{w} s, {what}": text
                for w in WAITS
                for what, text in (
                    ("pegged in", f"{100 * by[w][m]['simple']['peg'] / t['stocks']['all']:.0f}% of stocks"),
                    ("expected", f"{by[w][m]['simple']['promised']['mean']:.1f}"),
                    ("paid", f"{by[w][m]['simple']['paid']['mean']:.1f}"),
                )
            }
            for m, name in WITH.items()
        ]
    )


def _paper_table(t: dict) -> str:
    here = t["paper"]

    def row(name: str, theirs: str, mine: str) -> dict:
        out = {"% of crossing at once": name}
        for w in WAITS:
            out[f"theirs, {w} s"] = f"{100 * PAPER_PAID[theirs][w] / PAPER_CROSS:.0f}" if theirs else ""
            out[f"here, {w} s"] = f"{here[str(w)][mine]['mean']:.0f}" if mine else ""
        return out

    return R.table(
        [
            row("rest, then cross", "post", "post"),
            row("rule on the imbalance", "imbalance", "imbalance"),
            row("their neural network", "network", ""),
            row(WAYS["peg"], "", "peg"),
            row(WAYS["chase"], "", "chase"),
            row("tuned for each stock", "", "tuned"),
        ]
    )


def _maker_table(x: dict) -> str:
    rows = [
        {"stocks and policy chosen with": "nothing: every stock, always there"} | _account(x["lists"]["everywhere"])
    ]
    for m, name in WITH.items():
        rows.append({"stocks and policy chosen with": name} | _account(x["lists"][f"{m}, both"]))
    return R.table(rows)


def _account(row: dict) -> dict:
    return {
        "stocks": f"{row['stocks']:,}",
        "promised, $ a day": R.usd(row["promised"]["mean"]),
        "a day left out says": R.usd(row["left out"]["own"]["mean"]) if "left out" in row else "",
        "paid in the queue, $ a day": _usd(row["paid"]),
    }


def _predictions(res: dict) -> str:
    """What was written down before each run, next to what came out."""
    t, x = res["trade"], res["make"][f"{ADD:.2f}"]
    paid, fees = (t["paid"]["60"][f] for f in FEES)
    by, lag, post = t["chosen by"]["60"]["before fees"], t["lag"]["60"], t["speed"]["post"]
    minute, five = (t["less"][str(w)]["before fees"] for w in WAITS)
    one, wide = "one tick", "above 5 ticks"
    touch, queue = x["lists"]["touch, both"], x["lists"]["fifo, both"]
    away = {m: x["manners"][one][m]["stays"] for m in MODELS}
    first, second = ({m: by[m][f"{r} round"] for m in MODELS} for r in ("first", "second"))

    def at(rule: str, group: str = "all", of: dict = paid) -> dict:
        return of[rule][group]

    def later(kind: str, ms: str) -> float:
        return lag[kind][ms]["all"]["mean"] - lag[kind]["0"]["all"]["mean"]

    def gap(of: dict, pair: str, group: str = "all") -> str:
        return f"{of[pair][group]['mean']:+.1f}"

    rows = [
        (
            "1",
            "One-tick stocks, 60 s: rest-then-cross pays 85 to 100% of crossing, the tuned rule 55 to 75%.",
            f"{at('post', one)['mean']:.1f} and {at('first round', one)['mean']:.1f}",
            "half",
        ),
        (
            "1",
            "In all stocks the tuned rule beats the best plain tactic by at least 5 points.",
            _less(at("first round, simple"), at("first round")),
            "no",
        ),
        (
            "1",
            "Tuned with touch fills or with the queue, it pays the same within 1 point.",
            f"{first['touch']['paid']['mean']:.1f} and {first['fifo']['paid']['mean']:.1f}",
            "yes",
        ),
        (
            "1",
            "Touch fills promise a bill at least 15 points too low, the queue is right within 3.",
            f"{_less(first['touch']['paid'], first['touch']['promised'])} and "
            f"{_less(first['fifo']['paid'], first['fifo']['promised'])} points too low",
            "half",
        ),
        (
            "1",
            "Crossing early after 50 ms instead of 5 costs under 5 points in one-tick stocks, after 500 ms more.",
            f"{_less(post['50'], post['5'])} and {_less(post['500'], post['5'])}",
            "half",
        ),
        (
            "1",
            "Above 5 ticks tuning gains under 3 points.",
            _less(at("first round, simple", wide), at("first round", wide)),
            "yes",
        ),
        (
            "2",
            "One-tick stocks: following and crossing early beats only following by 6 to 12 points, after fees by 0 to 4.",
            f"{_less(at('chase', one), at('second round', one))} and "
            f"{_less(at('chase', one, fees), at('second round', one, fees))}",
            "half",
        ),
        (
            "2",
            "Above 5 ticks, crossing when the spread is tight gains 3 to 10 points.",
            _less(at("chase", wide), at("second round", wide)),
            "no",
        ),
        (
            "2",
            "Which fill model does the tuning still does not matter (within 1 point).",
            f"{second['touch']['paid']['mean']:.1f} and {second['fifo']['paid']['mean']:.1f}",
            "yes",
        ),
        (
            "2",
            "An order that follows 5 ms late pays under 1 point more than one that moves at once, 50 ms late 1 to 2, half a "
            "second late 3 to 5.",
            R.join([f"{later('chase', ms):.1f}" for ms in ("5", "50", "500")]),
            "one of three",
        ),
        (
            "maker",
            "One that is always there loses in the queue in at least 95% of the stocks.",
            f"{100 * (1 - x['gains']['fifo']['always'] / x['stocks']):.1f}%",
            "yes",
        ),
        (
            "maker",
            "Touch fills see a gain in at least 10% of them.",
            f"{100 * x['gains']['touch']['always'] / x['stocks']:.0f}% ({100 * x['gains']['touch']['best'] / x['stocks']:.0f}% "
            "if it may step aside)",
            "no",
        ),
        (
            "maker",
            "One-tick stocks: touch fills send it aside in at least two thirds, the queue keeps it there in at least half.",
            f"{100 * (1 - away['touch']):.0f}% and {100 * away['fifo']:.0f}%",
            "half",
        ),
        (
            "maker",
            "The list made with touch fills promises a gain and loses on every later day.",
            f"{sum(v < 0 for v in touch['paid each day'])} of {len(touch['paid each day'])} days",
            "yes",
        ),
        (
            "maker",
            "The queue's own list is under a quarter as long and does not clearly lose.",
            f"{100 * queue['stocks'] / touch['stocks']:.0f}% as long; {_usd(queue['paid'])} a day",
            "half",
        ),
        (
            "maker",
            "The L2 estimate's list ends closer to the queue's than to that of touch fills.",
            f"{R.usd(x['lists']['l2, both']['paid']['mean'])}, against {R.usd(queue['paid']['mean'])} and "
            f"{R.usd(touch['paid']['mean'])}",
            "yes",
        ),
        (
            "3",
            "One-tick stocks, 60 s: following both ways pays the same as following one way, within 2 points.",
            gap(minute, "peg - chase", one),
            "yes",
        ),
        (
            "3",
            "Above 5 ticks it pays 3 to 15 points more within a minute, and less within five.",
            f"{gap(minute, 'peg - chase', wide)} and {gap(five, 'peg - chase', wide)}",
            "half",
        ),
        (
            "3",
            "In all stocks it pays 1 to 7 points more within a minute, and within five the two are at most 4 apart.",
            f"{gap(minute, 'peg - chase')} and {gap(five, 'peg - chase')}",
            "yes",
        ),
        (
            "3",
            "It beats rest-then-cross by at least 4 points within a minute and 8 within five.",
            f"{_less(at('post'), at('peg'))} and {_less(*(t['paid']['300']['before fees'][r]['all'] for r in ('post', 'peg')))}",
            "half",
        ),
        (
            "3",
            "A desk that moves such an order by itself, 5 ms late, pays up to 2 points more than the exchange's version.",
            f"{later('peg', '5'):+.1f}",
            "no, less",
        ),
        (
            "3",
            "Choosing between the plain ways with touch fills costs 2 to 6 points within a minute, under 2 within five. (Written "
            "when two of the ten days were in.)",
            R.join(
                [
                    f"{c['touch']['simple']['paid']['mean'] - c['fifo']['simple']['paid']['mean']:.1f}"
                    for c in (t["chosen by"][str(w)]["before fees"] for w in WAITS)
                ]
            ),
            "half",
        ),
    ]
    right, wrong = (sum(row[-1].startswith(word) for row in rows) for word in ("yes", "no"))
    count = f"Of {len(rows)} expectations {right} came true, {len(rows) - right - wrong} in part and {wrong} not at all"
    table = R.table([dict(zip(("round", "I expected", "it came out", ""), row)) for row in rows])
    return f"<details>\n<summary>{count}. Here are all of them.</summary>\n\n{table}\n\n</details>"


SOURCES = {
    "submit and leave": "https://www.cis.upenn.edu/~mkearns/papers/rlexec.pdf",
    "fill probabilities": "https://moallemi.com/ciamac/papers/deep-lob-2021.pdf",
    "pegged": "https://www.govinfo.gov/content/pkg/FR-2015-03-26/pdf/2015-06891.pdf",
    "one way": "https://www.interactivebrokers.com/en/trading/orders/pegged-to-primary.php",
    "credits": "https://www.govinfo.gov/content/pkg/FR-2019-04-12/html/2019-07242.htm",
    "2027": "https://public-inspection.federalregister.gov/2026-11997.pdf",
    "constant": "https://arxiv.org/abs/1106.5040",
    "simulators": "https://arxiv.org/abs/2603.24137",
    "reinforcement": "https://arxiv.org/abs/2507.06345",
    "queue-reactive": "https://arxiv.org/abs/1312.0563",
    "placement": "https://arxiv.org/abs/1210.1625",
    "anatomy": "https://conference.nber.org/conf_papers/f145256/f145256.pdf",
    "shadow": "https://arxiv.org/abs/2609.18019",
    "real fills": "https://arxiv.org/abs/2502.18625",
}


def write(res: dict) -> str:
    meta, t, o, low, top = res["meta"], res["trade"], res["orders"], *(res["make"][f"{a:.2f}"] for a in (ADD, TOP_ADD))
    before, after = ({w: {r: g["all"] for r, g in t["paid"][str(w)][f].items()} for w in WAITS} for f in FEES)
    one_before, one_after = (t["paid"]["60"][f] for f in FEES)
    less, bills, filled, lag = ({w: t[k][str(w)] for w in WAITS} for k in ("less", "bills", "filled", "lag"))
    menu = {w: {m: c["simple"] for m, c in t["chosen by"][str(w)]["before fees"].items()} for w in WAITS}
    queues, known, bps = t["queues"]["60"], t["stocks"]["all"], t["cross_bps"]["all"]["mean"]
    busy, dollars = (
        t["activity"]["300"][0],
        {w: {r: g["by dollars"] for r, g in t["paid"][str(w)]["before fees"].items()} for w in WAITS},
    )
    touch, queue, every = (low["lists"][k] for k in ("touch, both", "fifo, both", "everywhere"))
    top_touch, top_queue, best_touch, best_queue = (
        top["lists"][f"{k}, {what}"] for what in ("both", "stocks") for k in ("touch", "fifo")
    )
    off, manner, gains = o["off"], low["manners"]["all"], low["gains"]
    losing, own, true = sum(v < 0 for v in touch["paid each day"]), *(touch["left out"][k] for k in ("own", "queue"))
    nearer = [x for x, b in o["by_stock"].items() if abs(b["queue"] - b["real"]) < abs(b["touch"] - b["real"])]
    aside = low["by policy"]["one tick"]
    shy = {m: aside[str(Policy(ASIDE[-2]))][m]["mean"] for m in MODELS}
    minutes = [sum(x) / 60 for x in meta["seconds"]]

    def m(c: dict, digits: int = 0) -> str:
        return f"{c['mean']:.{digits}f}"

    def share(c: dict) -> str:
        return f"{100 * c['mean']:.0f}%"

    def picks(model: str, wait: int) -> str:
        return f"{100 * menu[wait][model]['peg'] / known:.0f}%"

    def points(
        pair: str, wait: int, group: str = "all"
    ) -> float:  # by how much the second way is cheaper than the first
        return less[wait]["before fees"][pair][group]["mean"]

    def dearer(
        model: str, wait: int, fees: str = "before fees", menu: str = "simple"
    ) -> float:  # than choosing with the queue
        by = t["chosen by"][str(wait)][fees]
        return by[model][menu]["paid"]["mean"] - by["fifo"][menu]["paid"]["mean"]

    def off_by(rule: str, wait: int, model: str) -> float:  # how far a model's bill is above the queue's
        return bills[wait][rule][model]["mean"] - bills[wait][rule]["fifo"]["mean"]

    lines = [
        "# 12 · Two jobs of a trading desk",
        "",
        f"*Generated by `python -m markout.lob.desks` from {len(meta['days'])} NASDAQ ITCH sample days ({meta['days'][0]} to "
        f"{meta['days'][-1]}): {meta['messages'] / 1e9:.2f} billion messages, {meta['jobs'] / 1e6:.1f} million orders to work, and "
        "a market maker in every stock.*",
        "",
        "## The question",
        "",
        "Reports 02 to 11 are about fills. This one puts them to work. Trading firms "
        f"[run simulators]({SOURCES['simulators']}) to compare ways of getting an order done, to estimate what it will cost, and to "
        "test quotes before they go live. I do these jobs here on real days, in every stock that trades enough, next to the baselines "
        "of published studies. What does an honest fill model change there, the decision or only the expected bill?",
        "",
        "**Answer.** The decision too, in both jobs and for the same reason: an order that moves gives up its place in the line, and "
        "touch fills charge nothing for that. *A desk that has to trade* rests an order at the best price and goes after that price when "
        "it runs away. Should the order also step back when the others do, as an exchange's pegged order does? With a minute to go, "
        f"touch fills say yes in {picks('touch', 60)} of {known:,} stocks and the queue in {picks('fifo', 60)}. On five later days a desk "
        f"that asks the queue pays {m(menu[60]['fifo']['paid'])}% of the cost of crossing the spread at once, one that asks touch fills "
        f"{m(menu[60]['touch']['paid'])}% (they had promised {m(menu[60]['touch']['promised'])}%), and an order that rests in one place, "
        f"the usual baseline of published studies, {m(before[60]['post'])}%. With five minutes to go the three pay "
        f"{m(menu[300]['fifo']['paid'])}%, {m(menu[300]['touch']['paid'])}% and {m(before[300]['post'])}%. (Is the queue right? On "
        f"{o['sampled']:,} orders that existed its bill came out {off['queue']['mean']:.1f} points too high, that of touch fills "
        f"{-off['touch']['mean']:.0f} too low.) *A small market maker*, who may stay away, should stay away. Touch fills pick "
        f"{touch['stocks']} stocks for it and promise {R.usd(touch['promised']['mean'])} a day; in the queue those stocks lose "
        f"{R.usd(-touch['paid']['mean'])}. The {queue['stocks']} stocks the queue itself picks lose {R.usd(-queue['paid']['mean'])}. That "
        "part is luck and not fills: pick from enough stocks, and some look good.",
        "",
        "## A desk that has to trade",
        "",
        "**The job.** Every minute from 9:45 to 15:45, in every stock, the desk has 100 shares to buy and 100 to sell. A large order "
        "that is worked over the day (a TWAP) is a row of such pieces. Each has to be done within 60 s, and in a second version within "
        "300 s. Its cost is the price paid against the mid at the moment it started, what desks call the implementation shortfall. A "
        "purchase and a sale always start together, so a market that drifts "
        "favors neither. I give the cost in percent of what crossing the spread at once costs, which is "
        f"{_ci(t['cross_bps']['all'])} bps of the price in the average stock.",
        "",
        "**The ways to do it.**",
        "",
        R.bullets(
            [
                "*Cross at once*: a market order. This is the 100%.",
                "*Rest, then cross*: a limit order at the best price, and what is left when time is up crosses the spread. This is "
                f"the baseline of [Maglaras, Moallemi and Wang (2022)]({SOURCES['fill probabilities']}), of [Cheridito and Weiss "
                f"(2025)]({SOURCES['reinforcement']}) and, with a price of its own choice, of [Nevmyvaka, Feng and Kearns "
                f"(2006)]({SOURCES['submit and leave']}).",
                "*Imbalance rule*: cross or rest, depending on how the displayed size leans when the order starts. Which of the two, for "
                "each stock and each fifth of the imbalance, is learned from the early days. The 2022 paper uses a finer version.",
                "*Follow both ways*: the same resting order, kept at the best price of everybody else, wherever that goes. Exchanges "
                f"offer this as an order type, the [pegged order]({SOURCES['pegged']}), and move it themselves, at once.",
                "*Follow one way*: the order goes after the price when that runs away, but it does not step back. When everybody else "
                "leaves its price it stays, alone and first in line, as an order that rests in one place does. The desk moves it, or a "
                f"broker that [works orders this way]({SOURCES['one way']}), and each move takes 5 ms.",
                f"*Tuned for each stock*: the cheapest of {meta['tactics']['60']} tactics ({meta['tactics']['300']} for 300 s). They are "
                "the ones above with more or less patience, and orders that cross early when little is left on the other side, or when "
                "the spread is tight for this stock.",
            ]
        ),
        "",
        f"**The rules.** Every choice is made stock by stock on the five earlier days ({meta['early'][0]} to {meta['early'][-1]}) and "
        f"paid on the five later ones ({meta['late'][0]} to {meta['late'][-1]}). Paid means filled when the order's turn in the queue "
        "comes, the model that [report 09](09_real_orders.md) checked against real orders. The stocks are those that count in "
        f"[report 11](11_whole_exchange.md) on at least {MIN_DAYS} of the earlier days, without the ten I designed the tactics on: "
        f"{known:,} stocks and {t['jobs']['test'] / 1e6:.1f} million orders on the later days. Whatever the desk does "
        "arrives 5 ms after what it saw, the first order and the market order included. Only the pegged order moves at once. Taking "
        "costs 0.30 cents a share, the most an exchange may charge, and resting earns 0.20. (In 2019 NASDAQ paid its more active "
        f"members [0.25 to 0.305]({SOURCES['credits']}).) Brackets are 95% intervals in which a day is one observation.",
        "",
        mp.picture("m_tactics", "Cost of five ways to work an order, before and after fees, within 60 and 300 seconds"),
        "",
        _paid_table(t),
        "",
        "**Go after the price.** The hardest baseline is not the one these studies use. An order that goes after the price saves "
        f"another {points('post - chase', 60):.0f} points within a minute and {points('post - chase', 300):.0f} within five. In the "
        f"average stock that is about ${points('post - chase', 60) * bps:.0f} and ${points('post - chase', 300) * bps:.0f} on every "
        "million dollars traded. More of it trades while it rests: "
        f"{share(filled[60]['chase']['fifo'])} instead of {share(filled[60]['post']['fifo'])} in a minute, "
        f"{share(filled[300]['chase']['fifo'])} instead of {share(filled[300]['post']['fifo'])} in five. An order that stays put is "
        "left behind when the price moves away, and then it crosses at a worse price than it could have had at the start.",
        "",
        "**Step back only if there is time.** When everybody else leaves our price, the pegged order leaves too and joins the end of "
        "another line. The one-way order stays. It is first in line now, and the next trader who comes to that price meets it. With a "
        f"minute to go that is worth {points('peg - chase', 60):.0f} points, and the pegged order hardly beats the one that rests in one "
        "place. With five minutes there is often time to wait in the new line for the better price, above all where a lot trades (% of "
        "crossing at once, a fifth of the stocks in each row):",
        "",
        _activity_table(t),
        "",
        "In the fifth that trades most, the pegged order is "
        f"{busy['chase']['mean'] - busy['peg']['mean']:.0f} points cheaper if there are five minutes. A desk that works mostly such stocks "
        "should look there: weighted by the dollars that trade in each stock, the pegged order pays "
        f"{m(dollars[60]['peg'])}% within a minute and {m(dollars[300]['peg'])}% within five, the one-way order {m(dollars[60]['chase'])}% "
        f"and {m(dollars[300]['chase'])}%.",
        "",
        "**Tuning helps in one place.** That is where the tick is large and fees do not count (within 60 s, % of crossing at once):",
        "",
        _group_table(t),
        "",
        "With a spread of one tick the line at the best price is long. An order may not get its turn before the price leaves, and when "
        "little is left on the other side, the price is about to leave. Crossing right then saves "
        f"{one_before['chase']['one tick']['mean'] - one_before['tuned']['one tick']['mean']:.0f} points. The longer the line, the more "
        f"it saves: {queues[1]['saved by tuning']['mean']:.0f} points with a line of 4 to 8 average trades, "
        f"{queues[2]['saved by tuning']['mean']:.0f} with 8 to 16, {queues[3]['saved by tuning']['mean']:.0f} beyond that, and nothing "
        f"with fewer than 4 ({queues[0]['saved by tuning']['mean']:+.0f}). But crossing costs half a cent a share more than resting "
        f"once fees count, and that eats all of it ({one_after['chase']['one tick']['mean']:.1f} against "
        f"{one_after['tuned']['one tick']['mean']:.1f}). A desk that pays its broker a flat commission sees the first number, one that "
        "pays the exchange's fees the second.",
        "",
        "**Is it a race?** Going after the price is not, crossing early is one to some degree (% of crossing at once):",
        "",
        _speed_table(t),
        "",
        "An order that goes after the price half a second late still beats rest-then-cross by "
        f"{before[60]['post']['mean'] - lag[60]['chase']['500']['all']['mean']:.1f} points within a minute. The first 5 ms cost the most, "
        "because that is when the new line forms. They count most where lines are long and there is time to get through them: in stocks "
        f"with a spread of about one tick the pegged order pays {m(lag[300]['peg']['0']['one tick'])}% within five minutes, since the "
        f"exchange moves it at once, and {m(lag[300]['peg']['5']['one tick'])}% if it came 5 ms later. Within a minute, over all stocks, "
        f"being late even helps it ({m(lag[60]['peg']['5']['all'])}% against {m(lag[60]['peg']['0']['all'])}%): at its old price it is "
        "first in line, and in those 5 ms somebody may still come. For crossing early, whoever acts at once pays "
        f"{t['speed']['peg']['5']['mean'] - t['speed']['peg']['0']['mean']:.0f} points less than whoever needs 5 ms.",
        "",
        "## What the fill model changes",
        "",
        mp.picture("m_bills", "The same orders on the same days, billed by four fill models"),
        "",
        "**The bill.** These are the same orders on the same later days. Within a minute touch fills are "
        f"{-off_by('post', 60, 'touch'):.0f} points too low for the order that rests in one place, {-off_by('chase', 60, 'touch'):.0f} for "
        f"the one that follows one way and {-off_by('peg', 60, 'touch'):.0f} for the one that follows both ways, more than the "
        "difference between any two of them. The more an order moves, the larger the error, because every move puts it at the end of a "
        "line and touch fills have no line. Trade-through, the careful rule, errs the other way, by "
        f"{off_by('post', 60, 'through'):.0f}, {off_by('chase', 60, 'through'):.0f} and {off_by('peg', 60, 'through'):.0f} points. The L2 "
        "estimate, which sees only the size at each price, is at most "
        f"{max(abs(off_by(r, w, 'l2')) for r in MOVES for w in WAITS):.1f} points off.",
        "",
        "**The choice.** So touch fills and the queue do not agree on how to follow the price. Here a desk picks, for each stock and on the "
        "early days, from the plain ways only: cross, rest, follow both ways or follow one way, with more or less patience (% of "
        "crossing at once, before fees; expected on the early days, paid in the queue on the later ones):",
        "",
        _choice_table(t),
        "",
        f"Within a minute touch fills send it to the pegged order in {picks('touch', 60)} of the stocks and the queue in "
        f"{picks('fifo', 60)}. Listening to touch fills costs {dearer('touch', 60):.1f} points there and {dearer('touch', 300):.1f} within "
        f"five minutes; after fees it is {dearer('touch', 60, 'after fees'):.1f} and {dearer('touch', 300, 'after fees'):.1f}. Trade-through "
        "is no safe choice either. It fills an order only when the price goes past it, which an order that steps back avoids. So even "
        f"with five minutes it picks the pegged order in only {picks('through', 300)}, where the queue does in {picks('fifo', 300)}, and "
        f"that costs {dearer('through', 300):.1f} points. The L2 estimate chooses much like the queue. With the whole list of tactics to "
        f"tune, touch fills cost {dearer('touch', 60, menu='tuned'):.1f} points within a minute and "
        f"{dearer('touch', 300, menu='tuned'):.1f} within five. And their forecast does not survive: {m(menu[60]['touch']['promised'])}% "
        f"expected, {m(menu[60]['touch']['paid'])}% paid. Whoever quotes a customer a price for the job, or asks whether a signal is worth "
        "more than it costs to trade on it, needs the level too.",
        "",
        f"**Orders that existed.** Is the queue's own bill right? NASDAQ's feed shows what became of real orders. {o['orders']:,} of "
        f"them, in the ten stocks and ten days of report 09, joined the best price and rested for {REST[0]:g} to {REST[1]:g} s. I took up "
        f"to {SAMPLE:,} a stock and day, {o['sampled']:,} in all. What they traded is on record, and what their owners pulled I charge at "
        "the other side's price at that moment. Then I put a copy right in front of each and let the fill models work out the bill.",
        "",
        mp.picture("m_real", "What real orders paid by stock, next to the bill by touch fills and by the queue"),
        "",
        f"The queue is off by {_ci(off['queue'], '{:+.1f}')} points, touch fills by {_ci(off['touch'], '{:+.1f}')}. Of the "
        f"queue's {off['queue']['mean']:.1f} points, {o['out of view']['mean']:.1f} come from my files and not from the queue: orders whose "
        "price left the ten levels those files keep, where the model stops following them. (The raw feed has every level, so the desk's own orders are "
        f"followed at any depth.) The queue is closer than touch fills in {len(nearer)} of the ten stocks, all but "
        f"{R.join([x for x in sorted(o['by_stock']) if x not in nearer])}, where prices leave the ten levels often and lines are short. "
        f"The L2 estimate comes out at {_ci(off['l2'], '{:+.1f}')}, partly by luck: with the better L2 rule of report 09 it is "
        f"{_ci(off['l2 matched'], '{:+.1f}')}. (The real orders cost {m(o['bill']['real'])}% of crossing at once. Their owners pulled them "
        "when the price ran away, and I charge a price that many of them never paid.)",
        "",
        "**Next to published numbers.** Maglaras, Moallemi and Wang test on eight large stocks with a one-tick spread. These are their "
        f"numbers for 2012 to 2014, and mine for the same eight ({R.join(t['paper']['60']['stocks'])}) on the later days, before fees:",
        "",
        _paper_table(t),
        "",
        "Rest-then-cross comes out the same within a minute and worse within five. My imbalance rule is weaker than theirs, which also "
        "knows the time of day and had its threshold picked on the days it was tested on. They did not try an order that follows the "
        "price. In these busy stocks the pegged one beats both simple rules already within a minute, and the one-way order, 5 ms behind it, "
        "does no better than the imbalance rule. With early crossing the tuned order comes near their network within a minute, but not "
        "within five. The years differ, so read this as a rough comparison. (Three of the eight, CSCO, INTC and MSFT, are among the ten I "
        "designed the tactics on, which flatters the last row a little.)",
        "",
        "## A desk that may stay away",
        "",
        "**The job.** A small market maker keeps 100 shares at the best bid and 100 at the best ask, from 9:45 to 15:45, in as many stocks "
        "as it likes. It follows the best prices 5 ms behind, holds at most 500 shares either way, and closes what it holds at the end "
        "by crossing. It gets 0.20 cents a share for what trades while resting and pays 0.30 for closing. Each fill counts as what it is "
        "worth against the mid a minute later, so that a position held for hours by luck decides nothing.",
        "",
        f"**The baseline** quotes every stock all day, the [constant strategy]({SOURCES['constant']}) of the literature on market making. "
        "A desk can try to do better in two ways. It can pick its stocks. And it can step aside: take its order off a side that shows less "
        f"than {100 * ASIDE[1]:.0f}% to {100 * ASIDE[-1]:.0f}% of the size at the best prices, since the price tends to go that way. "
        "Both are chosen for each stock on the early days, with one fill model, and paid on the later ones in the queue.",
        "",
        mp.picture(
            "m_maker", "Promised and paid by a market maker whose stocks and policy were chosen by four fill models"
        ),
        "",
        _maker_table(low),
        "",
        f"**Touch fills send it into a losing business.** Quoting everything loses {R.usd(-every['paid']['mean'])} a day, "
        f"{-every['cents']['mean']:.2f} cents a share. A maker that is always there gains in the queue in {gains['fifo']['always']} of "
        f"the {low['stocks']:,} stocks on the early days and in {gains['fifo']['always, later days']} on the later ones, "
        + (
            "and no stock is among both. "
            if gains["fifo"]["always, both"] == 0
            else f"{gains['fifo']['always, both']} in both. "
        )
        + f"Touch fills see a gain in {gains['touch']['always']}, and in {touch['stocks']} if the maker may step aside as well. Those "
        f"{touch['stocks']} lose on {'every one' if losing == len(touch['paid each day']) else losing} of the five later days. "
        f"(Counting the profit after the closing trade instead gives {R.usd(touch['realised']['mean'])} a day, about the same.)",
        "",
        f"**An honest fill model is not enough.** The queue's own {queue['stocks']} stocks promised {R.usd(queue['promised']['mean'])} a "
        f"day and lost {R.usd(-queue['paid']['mean'])}. I had not expected that. With {low['stocks']:,} stocks and "
        f"{meta['policies']} policies for each, some look good on five days by luck. A desk can find that out before it risks anything: "
        'choose on four of the early days, bill the fifth, and do that for each of the five. The column "a day left out says" shows it, '
        "with each model's own bill, and every list loses. So there are two errors, and they can be told apart. Touch fills promise "
        f"{R.usd(touch['promised']['mean'])}, and on a day left out they say {R.usd(own['mean'])} themselves: that is the luck. In the "
        f"queue the same picks lose {R.usd(-true['mean'])} on that day: the rest is the fills.",
        "",
        "**Faster, or with another limit?** Neither saves it. In stocks with a one-tick spread, over all ten days, the maker that is "
        f"always there loses {-aside['always']['fifo']['mean']:.2f} cents a share in the queue. Without any delay it is "
        f"{-aside['always, 0 ms']['fifo']['mean']:.2f}, with limits of 100 and 2,000 shares {-aside['always, 100 shares']['fifo']['mean']:.2f} "
        f"and {-aside['always, 2000 shares']['fifo']['mean']:.2f}.",
        "",
        "**With a better rebate.** Only the most active members get 0.30 cents a share. With that, the queue finds "
        f"{top_queue['stocks']} stocks and touch fills find {top_touch['stocks']} (the right half of the figure), and they lose "
        f"{R.usd(-top_queue['paid']['mean'])} and {R.usd(-top_touch['paid']['mean'])} a day. The best I found is a maker that is always "
        f"there and lets the queue pick only the stocks. It takes {best_queue['stocks']}, {best_queue['funds']} of them exchange-traded "
        f"funds, and comes out near zero: {_usd(best_queue['paid'])} a day. In the {best_touch['stocks']} that touch fills pick the same "
        f"way, it loses {R.usd(-best_touch['paid']['mean'])}.",
        "",
        "**When to step aside.** In stocks with a one-tick spread the two fill models give opposite advice:",
        "",
        mp.picture("m_aside", "Result per share of a market maker that steps aside from thin sides, by fill model"),
        "",
        "With touch fills, a maker that avoids thin sides loses less: "
        f"{aside['always']['touch']['mean']:+.2f} cents a share if it is always there, {shy['touch']:+.2f} if it stays only where at "
        f"least {100 * ASIDE[-2]:.0f}% of the size is. In the queue it loses more, {aside['always']['fifo']['mean']:+.2f} and "
        f"{shy['fifo']:+.2f}. It is the pegged order's mistake again: who steps aside gives up a place, and stands at the end of the line "
        "after coming back. Take a maker that has to quote every stock. If it is simply always there, it loses "
        f"{-manner['always']['paid']['mean']:.2f} cents a share on the later days. If it picks its policy with touch fills it loses "
        f"{-manner['touch']['paid']['mean']:.2f}, and even with the queue {-manner['fifo']['paid']['mean']:.2f}, so the baseline wins here "
        "too. (Each stock counts for as many shares as the maker that is always there trades in it. Otherwise a policy would look "
        "better or worse only because it trades less in some stocks. A maker that steps aside trades less and loses fewer dollars in "
        "all, but then staying at home is cheaper still.)",
        "",
        "## What a desk can take from this",
        "",
        R.bullets(
            [
                "Hold a new way to work an order against one that goes after the best price. Rest-then-cross is too easy to beat.",
                "With a minute to go, stay when the others step back. With five minutes and a busy stock go with them, as an exchange's "
                "pegged order does.",
                "Compare tactics that move or cancel in a model that has a line. Touch fills favor whatever moves most, trade-through "
                "whatever stays. Without order ids, the L2 estimate chooses nearly as well as the queue.",
                "Where a strategy may say no, use the queue, and bill every choice on a day it has not seen. Neither replaces the other.",
            ]
        ),
        "",
        "## What I expected",
        "",
        "I wrote these down before each run. The first job took three rounds. In the first, an order could follow the price one way or "
        "cross early, but not both. Like the studies I had taken rest-then-cross for the baseline to beat, and then following the price "
        f"was so good that my rule simply did that in "
        f"{100 * t['chosen by']['60']['before fees']['fifo']['first round']['chase'] / known:.0f}% of the stocks. The second round added "
        "orders that do both. The third added the order that follows both ways, which I had left out and should not have, since it is "
        "the one exchanges sell. So the second and third round looked at the same later days again. The numbers are those of the final "
        "code. The rule of the first round pays "
        f"{m(before[60]['first round'], 1)}% within a minute and {m(before[300]['first round'], 1)}% within five, the tuned one of today "
        f"{m(before[60]['tuned'], 1)}% and {m(before[300]['tuned'], 1)}%.",
        "",
        _predictions(res),
        "",
        "Everything else describes and does not test: what each fill model picks, the lines by length, the orders that existed, the "
        "eight stocks of the paper, the day left out, and what stepping aside costs a maker that has to quote every stock.",
        "",
        "## On your own data",
        "",
        "Any ITCH 5.0 file will do, and so will other tactics:",
        "",
        "```python",
        "from pathlib import Path",
        "from markout.lob import execution, itch",
        "",
        "cross, pegged = execution.Tactic(), execution.Tactic(wait=60, peg=True)",
        "one_way = execution.Tactic(wait=60, peg=True, back=False, lag=0.005)",
        "work = execution.Work(tactics=(cross, pegged, one_way))",
        'run = execution.run(itch.feed(Path("01302019.NASDAQ_ITCH50.gz")), work, only=("KO", "F"))',
        "run.average()  # what a share cost over its price: [stock, tactic, fill model]",
        "```",
        "",
        f"`markout.lob.maker` does the same for a market maker. Both jobs in every stock took {min(minutes):.0f} to {max(minutes):.0f} "
        "minutes a day on a laptop with 8 GB of memory that was busy with other things.",
        "",
        "## Is the code right?",
        "",
        "Both engines are written in C++ and read the raw feed once. Their tests ([orders to work](../tests/test_lob_execution.py), "
        "[market maker](../tests/test_lob_maker.py)) run them on random order streams and compare every order and every fill with a "
        "second version in Python, built on the reference simulator of report 02. They have to agree exactly. On 30 December 2019 both "
        "versions also ran in five real stocks (AMZN, CSCO, INTC, NFLX and SIRI), the C++ one on the raw feed and the Python one on the "
        "converted files. All 53,784 fills of the market maker are the same, and so are 17,756 of 17,760 costs of orders to work. The "
        "other four are one order in AMZN that had to go deeper into the book than the ten price levels those files keep.",
        "",
        "`make sanitize` runs both engines on random and broken feeds under the address and undefined-behavior sanitizers. [The study "
        "itself](../tests/test_lob_desks.py) is tested on made-up desks whose answers are planted. And the orders that existed check the "
        "fills against what really happened.",
        "",
        "Four mistakes got past all of that and came out in a separate check on real days:",
        "",
        R.bullets(
            [
                "The first version looked at the book in the middle of things. When an order is replaced, the feed takes the old one out "
                "and puts the new one in, and in between the book shows a price that nobody ever saw. Now the desk looks only once "
                "everything with the same time stamp is in. That changed next to nothing.",
                "An order that the desk moves by itself landed on the best price of the moment it arrived. Nobody knows that price 5 ms "
                "ahead. Now it goes to the price the desk saw. Within five minutes that costs the one-way order 1 to 2 points, within "
                "one next to nothing.",
                "It left a stock out on a later day if little traded in it that day. Nobody knows that in the morning. With those stocks "
                "back in, every way to trade costs 2 to 6 points more.",
                "It called an order pegged that never steps back. With the real one next to it, the first answer of this report, that the "
                "fill model changes only the bill of a desk that has to trade, turned out to be wrong.",
            ]
        ),
        "",
        "## Earlier work",
        "",
        f"- [Nevmyvaka, Feng and Kearns (2006)]({SOURCES['submit and leave']}) let a program learn when to change its limit price and "
        "compare it with an order that is submitted and left alone.",
        f"- [Maglaras, Moallemi and Wang (2022)]({SOURCES['fill probabilities']}) predict how long an order will wait and choose between "
        "resting and crossing.",
        f"- [Cheridito and Weiss (2025)]({SOURCES['reinforcement']}) let a program learn how to split what is left between resting at "
        "several prices and crossing, in a simulated market.",
        f"- [Huang, Lehalle and Rosenbaum (2015)]({SOURCES['queue-reactive']}) have the one earlier test I know of an order that follows "
        "the best price, both ways. The market is simulated from a model of one stock, and orders move it. Next to an order that crosses "
        "as soon as the price moves, following does better against the average price of the period and slightly worse against the price "
        "at the start.",
        f"- [Cont and Kukanov]({SOURCES['placement']}) work out how to split an order between resting and crossing when there are fees and "
        "several exchanges.",
        f"- [Beason and Wahal (2020)]({SOURCES['anatomy']}) take apart how four algorithms split the orders of 961 institutions into "
        "hundreds of small ones each.",
        f"- [Maciejewski (2026)]({SOURCES['shadow']}) proposes a simple benchmark for resting orders on futures: do what a real order next "
        "to you does.",
        f"- [Albers and others (2025)]({SOURCES['real fills']}) send real orders on one Bitcoin market: the likelier a fill, the worse what "
        "follows.",
        "",
        "I found no earlier comparison of these tactics under several fill models in every stock of an exchange, though I may have missed "
        "one.",
        "",
        "## Limitations",
        "",
        R.bullets(
            [
                "100 shares at a time, without impact. A large order is many of these, and they would get in each other's way. An order "
                "that rests longer may also move the market more: in the model of Huang, Lehalle and Rosenbaum that is why following the "
                "price does not win against the price at the start.",
                "The replay does not answer. When everybody else leaves a price, an order that stays stands there alone, and in a real "
                "market the others would see it. Here nobody reacts to it.",
                "Averages only. An order that waits longer carries more risk, and a desk may pay to be done sooner.",
                "Every order here joins the best price. Where the spread is wide, a desk could also quote inside it.",
                "NASDAQ's book only. A desk would also look at the other exchanges, where the price may be better or the line shorter. "
                "NASDAQ's own pegged order follows the best price of all exchanges, mine only that of NASDAQ.",
                "Ten sample days that NASDAQ chose, 2019 to 2021. From November 2027 the stocks with the narrowest spreads get a half-cent "
                f"tick, and the most an exchange may charge falls [from 0.30 to 0.10 cents]({SOURCES['2027']}). Both change the answer "
                "for the one-tick stocks, where fees decide whether tuning pays.",
                "5 ms is an assumption. A fast firm needs far less, a desk that goes through a broker may need more, and the table on "
                "delays shows how much that changes.",
                "Crossing pays the displayed prices. Hidden orders inside the spread would make it a little cheaper.",
                "The orders that existed are resting ones in ten stocks. They check the fills, not the whole job.",
                "The market maker is a very simple one: no forecast, no hedge, no prices of its own. That it loses says nothing about market "
                "making in general.",
            ]
        ),
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m markout.lob.desks", description=__doc__.split("\n\n")[0])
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
            i = run_day(path)
            print(
                f"{i['date']}: {i['stocks']:,} stocks, {i['jobs']:,} jobs, {i['orders']:,} orders of market makers, "
                f"{sum(i['seconds']):.0f} s"
            )
    if a.from_results:
        res = results.load(NAME)
        if res is None:
            raise SystemExit("no saved results: run `python -m markout.lob.desks` first")
    else:
        if len(days()) <= EARLY:
            raise SystemExit("too few simulated days: run `python -m markout.lob.desks --simulate` first")
        if not (DIR / "real_orders.parquet").exists():
            run_real_bills()
        results.save(NAME, study())
        res = results.load(NAME)
        assert res is not None
    figures(res)
    R.write("12_trading_desks", write(res))
    print("wrote reports/12_trading_desks.md")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
