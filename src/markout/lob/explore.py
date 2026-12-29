"""What would resting orders have earned? Answers from the days on this disk, one stock at a time.

`look` rests 100 shares at the best bid and at the best ask every five seconds, the grid of reports 02 and 07, keeps the
orders a rule picks (`markout.lob.rules`) and says what those earned, four times over: once for each fill model.
`follow` does the same for single orders. A result means little without the fill model behind it, so every answer names
the model and says how often it was right about real orders (report 09).

    from markout.lob import explore

    explore.look("SIRI", ["2019-01-30"], rule="imbalance > 0.5")

The tool server (`markout.server`) is a thin layer over these functions.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from markout.evaluation.days import jackknife_ci
from markout.learn.data import FEATURES, features
from markout.lob import lobster
from markout.lob.fills import END_NAMES, Orders, simulate
from markout.lob.l2 import match_cancels
from markout.lob.markouts import MAX_WAIT, SIZE, after_fill, mid_at, sample_orders
from markout.lob.rules import pick

HORIZONS = (1.0, 10.0, 60.0)  # seconds after a fill
MAIN = 10.0
BLOCK = 300.0  # seconds: what counts as one observation when there are too few days
NEED = 3  # days, for an interval across days


@dataclass(frozen=True)
class FillModel:
    engine: str  # its name in markout.lob.fills
    rule: str
    right: float  # share of the real orders that traded whose shares and moment it gets right (report 09)
    invented: float  # share of the fills it reports that never happened


FILL_MODELS = {
    "queue": FillModel(
        "fifo",
        "the order fills when everything displayed in front of it has traded or left; needs every order id (ITCH, LOBSTER)",
        0.973,
        0.0,
    ),
    "l2": FillModel(
        "l2",
        "the same line, estimated from the total size at each price: a cancel is matched to an earlier order by size and age",
        0.924,
        0.016,
    ),
    "touch": FillModel(
        "touch",
        "the whole order fills at the first trade at its price; what most backtests do, and too generous",
        0.576,
        0.264,
    ),
    "through": FillModel(
        "through",
        "the order fills only when a trade goes past its price; never wrong about a fill, but misses nearly all of them",
        0.029,
        0.0,
    ),
}

# what a rule can use: name -> (input of report 10, what it means). All are known when the order is placed and told from
# its side, so that one rule serves buys and sells.
COLUMNS: dict[str, tuple[str, str]] = {
    "own_queue": ("own queue", "shares resting at our price against the usual queue, log2: 0 usual, -1 half, 1 double"),
    "opposite_queue": ("opposite queue", "the same for the best price on the other side"),
    "imbalance": ("imbalance", "(ours - theirs) / (ours + theirs) at the best prices: 1 if all shares are on our side"),
    "imbalance_5": ("imbalance, 5 levels", "the same over five price levels"),
    "spread_ticks": ("spread in ticks", "the spread in ticks of one cent"),
    "spread_rel": ("spread", "the spread against its usual size, log2"),
    "microprice": ("microprice", "how far the size-weighted price leans our way, in usual half-spreads"),
    "flow_1s": ("order flow, 1 s", "net order flow our way over the last second, in usual queues, signed log2"),
    "flow_10s": ("order flow, 10 s", "the same over 10 s"),
    "flow_60s": ("order flow, 60 s", "the same over 60 s"),
    "trades_1s": (
        "trade flow, 1 s",
        "net aggressive trading our way over the last second, in usual queues, signed log2",
    ),
    "trades_10s": ("trade flow, 10 s", "the same over 10 s"),
    "trades_60s": ("trade flow, 60 s", "the same over 60 s"),
    "volume_10s": ("volume, 10 s", "shares traded over 10 s, in usual queues, log2(1 + x)"),
    "messages_1s": ("messages, 1 s", "order-book messages over the last second, log2(1 + x)"),
    "return_1s": (
        "return, 1 s",
        "how far the mid moved our way over the last second, in usual half-spreads, signed log2",
    ),
    "return_10s": ("return, 10 s", "the same over 10 s"),
    "return_60s": ("return, 60 s", "the same over 60 s"),
    "volatility_60s": ("volatility, 60 s", "size of the mid's moves over 60 s, in usual half-spreads, log2(1 + x)"),
    "volatility_300s": ("volatility, 300 s", "the same over 300 s"),
    "since_trade": ("since last trade", "seconds since the last trade, log10"),
    "last_trade": (
        "last trade",
        "the last trade's direction: 1 our way, -1 against us, 0 if it was in the middle of the spread or there was none yet",
    ),
    "since_move": ("since last move", "seconds since the mid last moved, log10"),
    "last_move": ("last move", "its direction: 1 our way, -1 against us, 0 if there was none yet"),
    "time_of_day": ("time of day", "0 at the open, 1 at the close"),
}


def stock_days() -> list[dict[str, str]]:
    """Every stock and day that can be asked about."""
    found = [(lobster.DATE, lobster.LOBSTER_DIR)] + [(d, lobster.ITCH_DIR / d) for d in lobster.itch_days()]
    return [
        {"stock": stock, "day": day}
        for day, folder in found
        for stock in sorted(p.name.removesuffix("_messages.parquet") for p in folder.glob("*_messages.parquet"))
        if (folder / f"{stock}_book.parquet").exists()
    ]


def check(stock: str, days: Sequence[str]) -> tuple[str, list[str]]:
    """The stock and the days as they are stored. Both are looked up in the list, never used to build a path first."""
    here, stock = stock_days(), stock.strip().upper()
    if not here:
        raise ValueError(
            "no days here yet. In a clone, `make lobster` fetches five free sample days; `python -m markout.lob.itch FILE` "
            "converts a day of NASDAQ's feed. If data/ is in another folder, set MARKOUT_HOME to that folder"
        )
    have = [x["day"] for x in here if x["stock"] == stock]
    if not have:
        raise ValueError(f"no days of {stock!r}; there are {', '.join(sorted({x['stock'] for x in here}))}")
    if missing := [d for d in days if d not in have]:
        raise ValueError(f"no {stock} on {', '.join(map(repr, missing))}; there are {', '.join(have)}")
    if not days or len(set(days)) < len(days):
        raise ValueError("name at least one day, and each day once")
    return stock, sorted(days)


def _load(stock: str, day: str) -> lobster.Day:
    return lobster.load_day(stock, None if day == lobster.DATE else day)


@dataclass(frozen=True)
class Grid:
    """Every order of one stock-day: what was known when it was placed, and what became of it under each fill model."""

    columns: dict[str, np.ndarray]
    block: np.ndarray  # which five minutes it was placed in
    filled: dict[str, np.ndarray]  # share of its 100 shares
    gain: dict[str, np.ndarray]  # that share x the markout in bps, one column per horizon; 0 without a fill

    def __len__(self) -> int:
        return len(self.block)


@lru_cache(maxsize=40)  # about 1.5 MB each
def grid(stock: str, day: str) -> Grid:
    d = _load(stock, day)
    s = sample_orders(d)
    t = s.decision_time[: len(s.orders) // 2]
    with np.errstate(divide="ignore", invalid="ignore"):  # an empty side of the book; those orders are dropped below
        x, _ = features(d, t)
    x = np.concatenate([x[:, 0], x[:, 1]])  # the buys, then the sells
    mid = mid_at(d, s.decision_time)
    ok = np.isfinite(mid)  # with one side of the book empty there is no price to judge an order by
    columns = {name: x[ok, FEATURES.index(feature)] for name, (feature, _) in COLUMNS.items()}
    columns["spread_ticks"] = np.rint(2.0 ** columns["spread_ticks"]).astype(np.float32)  # kept as a log there
    filled, gain = {}, {}
    for name, model in FILL_MODELS.items():
        cancels = match_cancels(d.messages, d.book) if name == "l2" else None
        f = simulate(d.messages, d.book, s.orders, model.engine, cancels=cancels)
        share = f.filled_qty / s.orders.size
        marks = [np.nan_to_num(after_fill(d, s.orders, f, h)) / mid * 1e4 for h in HORIZONS]
        filled[name], gain[name] = share[ok], (share[:, None] * np.column_stack(marks))[ok]
    return Grid(columns, ((s.decision_time[ok] - s.decision_time[0]) // BLOCK).astype(int), filled, gain)


def _estimate(total: np.ndarray, count: np.ndarray, digits: int = 4) -> dict[str, float | None]:
    """sum(total) / sum(count) over the observations, with a 95% interval that leaves each of them out in turn."""
    seen = count > 0
    total, count = total[seen], count[seen]
    if not len(total):
        return {"value": None, "low": None, "high": None}
    if len(total) < NEED:
        return {"value": round(float(total.sum() / count.sum()), digits), "low": None, "high": None}
    ci = jackknife_ci(lambda k: float(total[k].sum() / count[k].sum()), len(total))
    return {"value": round(ci["mean"], digits), "low": round(ci["lo"], digits), "high": round(ci["hi"], digits)}


def _summary(grids: list[Grid], masks: list[np.ndarray], models: Sequence[str]) -> dict[str, Any]:
    """What the picked orders did under each fill model."""
    across_days = len(grids) >= NEED
    unit = [np.full(len(g), k) if across_days else g.block + 1000 * k for k, g in enumerate(grids)]
    _, unit_of = np.unique(np.concatenate([u[m] for u, m in zip(unit, masks)]), return_inverse=True)
    n = np.bincount(unit_of).astype(float)

    def total(x: list[np.ndarray]) -> np.ndarray:
        return np.bincount(unit_of, np.concatenate([a[m] for a, m in zip(x, masks)]), len(n))

    out: dict[str, Any] = {}
    main = HORIZONS.index(MAIN)
    for name in models:
        share = total([g.filled[name] for g in grids])
        hit = total([(g.filled[name] > 0).astype(float) for g in grids])
        marks = [total([g.gain[name][:, h] for g in grids]) for h in range(len(HORIZONS))]
        out[name] = {
            "fill_rate": round(float(hit.sum() / n.sum()), 4) if n.sum() else None,
            "earned_per_order_bps": _estimate(marks[main], n),
            "markout_per_filled_share_bps": {
                f"{h:g}s": _estimate(m, share) if h == MAIN else _estimate(m, share)["value"]
                for h, m in zip(HORIZONS, marks)
            },
        }
    real, claimed = out["queue"]["fill_rate"], out["touch"]["fill_rate"]  # a queue fill is always a touch fill as well
    out["touch"]["share_of_its_fills_that_never_happen_in_the_queue"] = (
        round(1 - real / claimed, 4) if claimed else None
    )
    return out


def look(
    stock: str, days: Sequence[str], rule: str = "", split_by: str | None = None, groups: int = 5
) -> dict[str, Any]:
    """What the orders a rule picks would have earned. `split_by` cuts them into groups of about equal size by one column."""
    stock, days = check(stock, days)
    if split_by is not None and split_by not in COLUMNS:
        raise ValueError(f"no column named {split_by!r}; there are {', '.join(COLUMNS)}")
    if not 2 <= groups <= 10:
        raise ValueError("between 2 and 10 groups")
    grids = [grid(stock, d) for d in days]
    masks = [pick(rule, g.columns) if rule.strip() else np.ones(len(g), bool) for g in grids]
    posted, possible = sum(int(m.sum()) for m in masks), sum(map(len, grids))
    out: dict[str, Any] = {
        "stock": stock,
        "days": days,
        "rule": rule.strip() or "every order",
        "orders": posted,
        "share_of_all_orders": round(posted / possible, 4),
        "interval": "95%, a day is one observation"
        if len(days) >= NEED
        else "95%, five-minute blocks of the same day: it does not cover how days differ",
    }
    if posted == 0:
        return out | {"by_fill_model": {}, "reading": "The rule picks no order."}
    out["by_fill_model"] = by = _summary(grids, masks, list(FILL_MODELS))
    out["reading"] = _reading(by)
    if split_by is not None:
        x = np.concatenate([g.columns[split_by][m] for g, m in zip(grids, masks)])
        parts = []
        for lo, hi in cut(x, groups):
            inside = [m & (g.columns[split_by] >= lo) & (g.columns[split_by] <= hi) for g, m in zip(grids, masks)]
            parts.append(
                {
                    "from": round(float(lo), 4),
                    "to": round(float(hi), 4),
                    "orders": sum(int(m.sum()) for m in inside),
                    "by_fill_model": _summary(grids, inside, ("queue", "touch")),
                }
            )
        out["split_by"], out["groups"] = split_by, parts
        if len(parts) < groups:
            out["fewer_groups"] = f"{len(parts)} instead of {groups}: orders with the same {split_by} stay together"
    return out


def cut(x: np.ndarray, groups: int) -> list[tuple[Any, Any]]:
    """The lowest and highest value of each of at most `groups` groups of about equal size; equal values stay together."""
    value, count = np.unique(finite(x) + 0.0, return_counts=True)  # + 0.0: no minus zero in the answers
    if not len(value):
        return []
    seen = np.cumsum(count)
    last = np.unique(
        np.searchsorted(seen, seen[-1] * np.arange(1, groups + 1) / groups - 1e-6)
    )  # where each share is full
    return list(zip(value[np.concatenate([[0], last[:-1] + 1])], value[last]))


def _reading(by: dict[str, Any]) -> str:
    """The numbers in a sentence or two, with the part that a touch-fill backtest would get wrong."""

    def verdict(e: dict[str, Any]) -> str:
        if e["low"] is None:
            return "too few observations to say whether that differs from zero"
        if e["low"] <= 0 <= e["high"]:
            return "not distinguishable from zero"
        return "a gain" if e["value"] > 0 else "a loss"

    e, p = (by[m]["earned_per_order_bps"] for m in ("queue", "touch"))
    text = f"In the queue an order earned {e['value']:+.4f} bps on average ({verdict(e)}), before fees and rebates."
    text += f" Filled at the touch it would seem to earn {p['value']:+.4f} ({verdict(p)})"
    if (made_up := by["touch"]["share_of_its_fills_that_never_happen_in_the_queue"]) is not None:
        text += f", with {made_up:.0%} of its fills made up"
    return text + "."


def finite(x: np.ndarray) -> np.ndarray:
    return x[np.isfinite(x)]


def column_ranges(stock: str, day: str) -> list[dict[str, Any]]:
    """Every column a rule can use: its meaning, and the range it covers on one stock-day."""
    stock, days = check(stock, [day])
    g = grid(stock, days[0])
    q = (0.05, 0.25, 0.5, 0.75, 0.95)
    return [
        {
            "column": name,
            "meaning": meaning,
            "quantiles_5_25_50_75_95": [round(float(v), 3) for v in np.quantile(finite(g.columns[name]), q)],
        }
        for name, (_, meaning) in COLUMNS.items()
    ]


ENDED = {
    "filled": "all its shares traded",
    "timeout": "its time was up",
    "level exit": "its price dropped out of the ten price levels the data shows",
    "halt": "trading was halted",
    "end of data": "the day was over",
    "rejected": "it was never placed: it would have traded at once, or its price is outside the ten levels the data shows",
    "no market": "it was never placed: its time is outside the hours of this day",
}


@dataclass(frozen=True)
class Order:
    seconds: float  # after midnight
    side: int  # +1 buy, -1 sell
    price: float | None = None  # dollars; the best price on its side if None
    shares: int = SIZE
    wait: float = MAX_WAIT  # seconds it rests


def follow(stock: str, day: str, orders: Sequence[Order]) -> list[dict[str, Any]]:
    """What becomes of single orders, in the queue and under touch fills."""
    stock, days = check(stock, [day])
    d = _load(stock, days[0])
    time = d.messages.time
    open_ = [bool(time[0] <= o.seconds < time[-1]) for o in orders]
    placed = iter(_follow(d, [o for o, ok in zip(orders, open_) if ok]) if any(open_) else [])
    hours = f"{clock(time[0])} to {clock(time[-1])}"
    never = {"filled": 0, "last_fill": None, "ended": "no market", "markout_bps": None}
    return [
        next(placed)
        if ok
        else {
            "time": clock(o.seconds),
            "side": "buy" if o.side > 0 else "sell",
            "hours_of_this_day": hours,
            "queue": never,
            "touch": never,
        }
        for o, ok in zip(orders, open_)
    ]


def _follow(d: lobster.Day, orders: Sequence[Order]) -> list[dict[str, Any]]:
    time, b = d.messages.time, d.book
    at = lobster.state_index(time, np.array([o.seconds for o in orders]))
    side = np.array([o.side for o in orders], dtype=np.int8)
    best = np.where(side > 0, b.bid_price[at, 0], b.ask_price[at, 0])
    price = np.array(
        [p if o.price is None else round(o.price * lobster.PRICE_SCALE) for o, p in zip(orders, best.tolist())],
        dtype=np.int64,
    )
    wait = np.array([o.seconds + o.wait for o in orders]) - time[at]
    placed = Orders.make(at, side, price, np.array([o.shares for o in orders], dtype=np.int64), wait)
    out: list[dict[str, Any]] = [
        {
            "time": clock(o.seconds),
            "side": "buy" if o.side > 0 else "sell",
            "price": round(float(p) / lobster.PRICE_SCALE, 4),
            "shares": o.shares,
            "best_bid": round(float(b.bid_price[i, 0]) / lobster.PRICE_SCALE, 4),
            "best_ask": round(float(b.ask_price[i, 0]) / lobster.PRICE_SCALE, 4),
        }
        for o, p, i in zip(orders, price, at)
    ]
    for name in ("queue", "touch"):
        f = simulate(d.messages, b, placed, FILL_MODELS[name].engine)
        marks = {h: after_fill(d, placed, f, h) / price * 1e4 for h in HORIZONS}
        for k, row in enumerate(out):
            if name == "queue":
                row["shares_ahead_at_start"] = int(f.queue_ahead[k])
            done = int(f.filled_qty[k])
            row[name] = {
                "filled": done,
                "last_fill": clock(float(f.fill_time[k])) if done else None,
                "ended": END_NAMES[int(f.end_reason[k])].replace("_", " "),
                "markout_bps": {f"{h:g}s": round(float(m[k]), 3) for h, m in marks.items()} if done else None,
            }
    return out


def clock(seconds: float) -> str:
    """34500.25 -> 09:35:00.250000."""
    us = round(seconds * 1e6)
    return f"{us // 3_600_000_000:02d}:{us // 60_000_000 % 60:02d}:{us // 1_000_000 % 60:02d}.{us % 1_000_000:06d}"
