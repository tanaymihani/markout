"""A trading desk's daily job in every stock of a NASDAQ day at once.

The job: buy, or sell, a round lot within a few minutes, as cheaply as possible. Every `every` seconds one of each
starts in every stock, and each is done by every tactic of the plan under the four fill models, as if the others did
not exist. The cost is the implementation shortfall: the price paid against the mid at the start.

A tactic (`Tactic`) rests an order at the best price of its own side or crosses the spread. Which one, for how long it
waits and whether the order moves, is what a desk has to choose; `markout.lob.desks` compares the choices. Whatever the
desk does takes time: it sees the book, and its order arrives `Work.latency`, `Tactic.delay` or `Tactic.lag` later.

The work is done in C++ (`cpp/execution.cpp`, fed by the same handler as `markout.lob.market`).
`tests/test_lob_execution.py` requires every job to cost the same as in a Python version built on `fills.simulate_python`.

    from pathlib import Path
    from markout.lob import execution, itch

    now, patient = execution.Tactic(), execution.Tactic(wait=60)
    run = execution.run(itch.feed(Path("01302019.NASDAQ_ITCH50.gz")), execution.Work(tactics=(now, patient)))
    run.average()  # what a share cost, as a fraction of its price: [stock, tactic, model], in the order of run.stocks
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from markout.lob.itch import read_ahead
from markout.lob.market import NS

FIFTHS = 5  # jobs are also added up by the share of the best quotes that stood on the far side at the start
LATENCY = 0.005  # seconds from seeing the book to an order of ours reaching it


@dataclass(frozen=True)
class Tactic:
    """How to do the job. Times in seconds."""

    wait: float = 0.0  # rest at the best price this long, then cross the spread with what is left; 0: cross at once
    peg: bool = False  # keep the order at the best price of all others, wherever that goes
    back: bool = True  # with `peg`: also away from the other side, when everybody else has left its price
    thin: float = 0.0  # cross earlier: once the far side shows less than this share of the best quotes; 0: never
    tight: float = 0.0  # cross earlier: once the spread is at most this many times its average so far today; 0: never
    delay: float = LATENCY  # from seeing that to crossing
    lag: float = 0.0  # with `peg`: from a new best price to the order's arrival there; 0: the exchange moves it

    def __str__(self) -> str:
        if self.wait == 0:
            return "cross"
        name = f"{('peg' if self.back else 'chase') if self.peg else 'post'} {self.wait:g}"
        name += f" lag {self.lag * 1000:g} ms" * (self.peg and self.lag > 0)
        name += f" thin {self.thin:g}" * (self.thin > 0) + f" tight {self.tight:g}" * (self.tight > 0)
        if (self.thin > 0 or self.tight > 0) and self.delay != LATENCY:
            name += f" after {self.delay * 1000:g} ms"
        return name


@dataclass(frozen=True)
class Work:
    """When jobs start, how large they are and what is tried. Seconds, after midnight for `first` and `last`."""

    first: float = 9.75 * 3600
    last: float = 15.75 * 3600
    every: float = 60.0
    staggered: bool = True  # every stock at its own moment of the minute, not all at once
    shares: int = 100
    # an order that stays where it is and gets deeper in the book than this is lost sight of; LOBSTER's files need 10
    levels: int = 10**6
    latency: float = LATENCY  # from the start of a job to the arrival of its first order
    tactics: tuple[Tactic, ...] = (Tactic(), Tactic(wait=60))


@dataclass(frozen=True)
class Run:
    stocks: pd.DataFrame  # one row per stock the feed's directory names, or per stock of `only`
    jobs: np.ndarray  # [stock, fifth]
    inverse_mid: np.ndarray  # [stock, fifth]: sum of 1 / mid at the start
    # sums over the jobs, both over the mid at the start: [stock, fifth, tactic, model], models as in fills.ALL_MODELS
    cost: np.ndarray  # what a share cost against it
    got: np.ndarray  # the share of the order that was filled while it rested
    done: dict  # the jobs of the traced stocks one by one: arrays, `cost` in dollars x 10^4 and `got` [job, tactic, model]
    feed: dict  # counts over the whole feed, and the seconds spent on it

    def average(self) -> np.ndarray:
        """What a share cost against the mid at the start, over that mid: [stock, tactic, model], as in `fills.ALL_MODELS`."""
        with np.errstate(invalid="ignore"):
            return self.cost.sum(axis=1) / self.jobs.sum(axis=1)[:, None, None]


def run(chunks: Iterable[bytes], work: Work, only: Sequence[str] = (), trace: Sequence[str] = ()) -> Run:
    """Do the work. `only` keeps the desk to these stocks; `trace` names stocks whose jobs are returned one by one."""
    from markout.lob import _itch

    def ns(seconds: float) -> int:
        return round(seconds * NS)

    engine = _itch.Execution(
        ns(work.first),
        ns(work.last),
        ns(work.every),
        work.staggered,
        work.shares,
        work.levels,
        ns(work.latency),
        [(ns(t.wait), t.peg, t.back, t.thin, t.tight, ns(t.delay), ns(t.lag)) for t in work.tactics],
        list(only),
        list(trace),
    )
    for chunk in read_ahead(chunks):
        engine.feed(chunk)
    engine.finish()
    raw = engine.bills()
    keep = np.isin(raw["symbol"], list(only)) if only else np.ones(len(raw["symbol"]), bool)
    n = raw["jobs"].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        stocks = {k: raw[k] for k in ("symbol", "market", "issue", "etp", "test", "round_lot", "messages")}
        stocks |= {"jobs": n, "price_usd": raw["mid"] / n / 1e4, "spread_ticks": raw["spread"] / n / 100}
        stocks |= {k: raw[k] for k in ("one_sided", "crossed", "halted", "spoiled")}
    done = engine.done()
    names = dict(zip(raw["locate"].tolist(), raw["symbol"]))
    done["symbol"] = np.array([names[k] for k in done.pop("locate").tolist()], dtype=object)
    done["start"] = done["start"] / NS
    return Run(
        stocks=pd.DataFrame(stocks)[keep].reset_index(drop=True),
        jobs=raw["jobs"][keep],
        inverse_mid=raw["inverse_mid"][keep],
        cost=raw["relative_cost"][keep],
        got=raw["relative_got"][keep],
        done=done,
        feed=engine.totals(),
    )
