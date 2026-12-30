"""A small market maker in every stock of a NASDAQ day at once.

It keeps one order at the best bid and one at the best ask, follows the best prices, holds no more than its limit and
closes what it holds at the end of the shift by crossing the spread. Unlike the orders of `markout.lob.market` its orders
depend on each other: what is filled changes what it holds, and that decides what it quotes next. So this is a profit,
not an average over orders.

A policy (`Policy`) says when it steps aside: no order on a side that shows less than a given share of the best quotes.
Every policy runs under the four fill models, each with its own orders and money, and `markout.lob.desks` compares them.

The work is done in C++ (`cpp/maker.cpp`). `tests/test_lob_maker.py` requires every fill to be the same as in a Python
version built on `fills.simulate_python`.

    from pathlib import Path
    from markout.lob import itch, maker

    run = maker.run(itch.feed(Path("01302019.NASDAQ_ITCH50.gz")), maker.Shift(policies=(maker.Policy(), maker.Policy(aside=0.3))))
    run.net(rebate=0.20, fee=0.30)      # dollars: [stock, policy, model], in the order of run.stocks
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from markout.lob.execution import LATENCY
from markout.lob.itch import read_ahead
from markout.lob.market import NS

MARKS = (10.0, 60.0)  # seconds after a fill at which it is compared with the mid


@dataclass(frozen=True)
class Policy:
    aside: float = 0.0  # no order on a side with less than this share of the best quotes; 0: always there
    limit: int = 500  # shares it may hold, long or short
    delay: float = LATENCY  # seconds from what it sees to a change of its orders

    def __str__(self) -> str:
        name = f"aside {self.aside:g}" if self.aside > 0 else "always"
        return (
            name
            + f", {self.limit} shares" * (self.limit != 500)
            + f", {self.delay * 1000:g} ms" * (self.delay != LATENCY)
        )


@dataclass(frozen=True)
class Shift:
    """Seconds after midnight."""

    first: float = 9.75 * 3600
    last: float = 15.75 * 3600
    shares: int = 100  # an order
    policies: tuple[Policy, ...] = (Policy(),)


@dataclass(frozen=True)
class Run:
    stocks: pd.DataFrame  # one row per stock the feed's directory names, or per stock of `only`
    # [stock, policy, model], models as in fills.ALL_MODELS, money in dollars:
    cash: np.ndarray  # the profit once the position is closed, before fees
    edge: np.ndarray  # what the fills earned against the mid just before each
    marked: np.ndarray  # [..., horizon]: what they earned against the mid MARKS seconds later
    added: np.ndarray  # shares traded by resting orders
    taken: np.ndarray  # shares traded to close the position
    orders: np.ndarray  # orders sent, moves included
    trades: pd.DataFrame  # the fills of the traced stocks one by one
    feed: dict  # counts over the whole feed, and the seconds spent on it

    def net(self, rebate: float, fee: float) -> np.ndarray:
        """The profit in dollars after a rebate for added and a fee for taken shares, both in cents a share."""
        return self.cash + (rebate * self.added - fee * self.taken) / 100


def run(chunks: Iterable[bytes], shift: Shift, only: Sequence[str] = (), trace: Sequence[str] = ()) -> Run:
    """Make markets. `only` keeps the maker to these stocks; `trace` names stocks whose fills are returned one by one."""
    from markout.lob import _itch

    def ns(seconds: float) -> int:
        return round(seconds * NS)

    engine = _itch.Maker(
        ns(shift.first),
        ns(shift.last),
        shift.shares,
        [ns(h) for h in MARKS],
        [(p.aside, p.limit, ns(p.delay)) for p in shift.policies],
        list(only),
        list(trace),
    )
    for chunk in read_ahead(chunks):
        engine.feed(chunk)
    engine.finish()
    raw = engine.accounts()
    keep = np.isin(raw["symbol"], list(only)) if only else np.ones(len(raw["symbol"]), bool)
    stocks = {k: raw[k] for k in ("symbol", "market", "issue", "etp", "test", "round_lot", "messages")}
    t = engine.trades()
    names = dict(zip(raw["locate"].tolist(), raw["symbol"]))
    models = raw["cash"].shape[2]
    trades = {
        "symbol": [names[k] for k in t["locate"].tolist()],
        "policy": t["trader"] // models,
        "model": t["trader"] % models,
    }
    trades |= {"time": t["ts"] / NS, "side": t["side"], "shares": t["shares"], "price": t["price"]}
    return Run(
        stocks=pd.DataFrame(stocks)[keep].reset_index(drop=True),
        cash=raw["cash"][keep] / 1e4,
        edge=raw["edge"][keep] / 1e4,
        marked=raw["marked"][keep] / 1e4,
        added=raw["added"][keep],
        taken=raw["taken"][keep],
        orders=raw["orders"][keep],
        trades=pd.DataFrame(trades),
        feed=engine.totals(),
    )
