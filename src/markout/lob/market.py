"""Resting orders in every stock of a NASDAQ day at once.

`simulate` answers for one stock whose day fits in memory. This runs the same experiment on the whole
exchange in one pass over the raw feed: every `every` seconds one order at the best bid and one at
the best ask of every stock, each followed under the four fill models until it fills, expires or drops
out of the visible levels, and every filled share marked to the mid later on. No files are written on
the way; a day of 270 to 460 million messages takes 50 to 85 seconds and up to 0.9 GB of memory.

The work is done in C++ (`cpp/itch.hpp` reads the feed and keeps the books, `cpp/market.cpp` the orders).
There is no Python version of it: the reference is `fills.simulate_python`, and `tests/test_lob_market.py`
requires every single order to come out the same.

    from pathlib import Path
    from markout.lob import itch, market

    run = market.run(itch.feed(Path("01302019.NASDAQ_ITCH50.gz")))
    run.stocks.sort_values("trades").tail()      # one row per stock
    run.leans                                    # the same, split by which side of the book showed more
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from markout.lob.fills import ALL_MODELS
from markout.lob.itch import read_ahead
from markout.lob.lobster import LEVELS, SESSION, TICK
from markout.lob.markouts import EVERY, HORIZONS, MAX_WAIT, SIZE

NS = 1_000_000_000
# How the displayed shares at the best prices leaned when an order was placed (`lean_of` in cpp/market.hpp):
# at least twice as many on the other side, neither, at least twice as many on the order's own side.
LEANS = ("against", "even", "with")


@dataclass(frozen=True)
class Plan:
    """When orders are placed and how long they rest; seconds, after midnight for `first` and `last`."""

    first: float = SESSION[0]
    last: float = SESSION[1] - MAX_WAIT - max(HORIZONS)
    every: float = EVERY
    wait: float = MAX_WAIT
    shares: int = SIZE
    levels: int = LEVELS  # an order beyond this many price levels is lost sight of, as in LOBSTER's files


REPORTS = Plan()  # the experiment of reports 02, 07 and 11


@dataclass(frozen=True)
class Run:
    stocks: pd.DataFrame  # one row per stock the feed's directory names
    leans: pd.DataFrame  # one row per stock and lean: the orders split by the signal in `LEANS`
    orders: pd.DataFrame  # one row per order, only for the traced stocks
    feed: dict  # counts over the whole feed, and the seconds spent on it


def available() -> bool:
    """Whether the C++ extension is built (`make cpp`; the wheels bring it)."""
    try:
        from markout.lob import _itch  # noqa: F401
    except ImportError:
        return False
    return True


def run(chunks: Iterable[bytes], plan: Plan = REPORTS, trace: Sequence[str] = ()) -> Run:
    """Send the feed through the exchange. `trace` names stocks whose orders are returned one by one."""
    from markout.lob import _itch

    def ns(seconds: float) -> int:
        return round(seconds * NS)

    engine = _itch.Market(
        ns(plan.first),
        ns(plan.last),
        ns(plan.every),
        ns(plan.wait),
        plan.shares,
        [ns(h) for h in HORIZONS],
        plan.levels,
        list(trace),
    )
    for chunk in read_ahead(chunks):
        engine.feed(chunk)
    engine.finish()
    raw = engine.summaries()
    return Run(_stocks(raw, plan), _leans(raw, plan), _orders(engine.records(), raw, plan), engine.totals())


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a / b, NaN where nothing was counted."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, a / b, np.nan)


def _stocks(raw: dict, plan: Plan) -> pd.DataFrame:
    n = raw["decisions"]
    out = {k: raw[k] for k in ("symbol", "market", "issue", "etp", "test", "round_lot", "messages")}
    out |= {
        "quoted": _ratio(n, n + raw["one_sided"]),  # share of the decision times with a bid and an ask
        "crossed": _ratio(raw["crossed"], n),
        "price_usd": _ratio(raw["mid"], n) / 1e4,
        "tick_bps": _ratio(raw["inverse_mid"], n) * TICK * 1e4,
        "spread_ticks": _ratio(raw["spread"], n) / TICK,
        "spread_bps": _ratio(raw["relative_spread"], n) * 1e4,
        "one_tick": _ratio(raw["one_tick"], n),
        **{k: raw[k] for k in ("trades", "traded", "hidden_trades", "hidden_traded")},
    }
    return pd.DataFrame(out | _outcomes({k: raw[k].sum(axis=1) for k in TALLY}, plan))


def _leans(raw: dict, plan: Plan) -> pd.DataFrame:
    names = {"symbol": np.repeat(raw["symbol"], len(LEANS)), "lean": np.tile(LEANS, len(raw["symbol"]))}
    return pd.DataFrame(names | _outcomes({k: raw[k].reshape(-1, *raw[k].shape[2:]) for k in TALLY}, plan))


# what the engine adds up over orders, for every stock and lean
TALLY = (
    *("orders", "queue", "log_queue", "orders_filled", "shares_filled", "marked", "gain", "relative_gain"),
    *("touch_only", "touch_only_shares", "touch_only_relative_gain", "in_part", "l2_only", "fifo_only"),
)


def _outcomes(t: dict, plan: Plan) -> dict:
    """Sums to averages. Markouts are per filled share, like `markouts.summarize_markouts`."""
    orders = t["orders"]
    out = {
        "orders": orders,
        "queue": _ratio(t["queue"], orders),
        "typical_queue": 2 ** _ratio(t["log_queue"], orders),  # geometric mean: a few huge queues do not set it
        "in_part": _ratio(t["in_part"], t["orders_filled"][:, ALL_MODELS.index("fifo")]),
        "l2_only": _ratio(t["l2_only"], orders),
        "fifo_only": _ratio(t["fifo_only"], orders),
        "touch_only": _ratio(t["touch_only"], orders),
        "touch_only_shares": _ratio(t["touch_only_shares"], orders * plan.shares),
    }
    for k, m in enumerate(ALL_MODELS):
        out[f"filled_{m}"] = t["orders_filled"][:, k]
        out[f"p_fill_{m}"] = _ratio(t["orders_filled"][:, k], orders)
        out[f"shares_{m}"] = _ratio(t["shares_filled"][:, k], orders * plan.shares)
        for j, h in enumerate(HORIZONS):
            shares = t["marked"][:, k, j]
            out[f"mk_{h:g}_{m}"] = _ratio(t["gain"][:, k, j], shares) / TICK
            out[f"mk_{h:g}_{m}_bps"] = _ratio(t["relative_gain"][:, k, j], shares) * 1e4
    for j, h in enumerate(HORIZONS):
        out[f"mk_{h:g}_touch_only_bps"] = _ratio(t["touch_only_relative_gain"][:, j], t["touch_only_shares"]) * 1e4
    return out


def _orders(rec: dict, raw: dict, plan: Plan) -> pd.DataFrame:
    """The traced orders, by stock, decision time and side (the ask first)."""
    names = dict(zip(raw["locate"].tolist(), raw["symbol"]))
    out = {
        "symbol": [names[k] for k in rec["locate"].tolist()],
        "decision_time": rec["decided"] / NS,
        "side": rec["side"],
        "lean": np.array(LEANS)[rec["lean"]],
        "price": rec["price"],
        "queue": rec["queue"],
        "mid": rec["mid"],
    }
    for k, m in enumerate(ALL_MODELS):
        filled = rec["filled"][:, k]
        out[f"filled_{m}"] = filled
        out[f"last_fill_{m}"] = np.where(filled > 0, rec["last_fill"][:, k] / NS, np.nan)
        for j, h in enumerate(HORIZONS):
            out[f"mk_{h:g}_{m}"] = _ratio(rec["gain"][:, k, j], filled) / TICK
    return pd.DataFrame(out).sort_values(["symbol", "decision_time", "side"], ignore_index=True)
