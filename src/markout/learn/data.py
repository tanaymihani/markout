"""Inputs and labels for report 10: one row for every order that could have been posted.

The orders are those of reports 07 to 09 (`sample_orders`): 100 shares at the best bid and at the best
ask every 5 s, resting for up to 60 s. An order is worth its filled share times what those shares gained
10 s after they were filled, in bps of the price; an order that never fills is worth 0. Each order gets
that label four times, once per fill model: touch, trade-through, the estimate from aggregated depth of report 09
("l2", size and age rule) and the real queue ("fifo"). Two more columns say what touch fills and the queue
give an order that is pulled as soon as the best price on its side moves (`pulled`).

The inputs come in two forms, and both use nothing after the moment of the decision:

* `x`, about forty features a trader would build by hand: the book now, order flow, trades and price
  moves over the last 1, 10 and 60 s, volatility, time of day, and what is typical for the stock.
* `events`, the last 128 messages as they came: side, type, size, distance from the best price, age,
  and the best quotes after each of them.

Everything is told from the side of the order. An input that favours a buy at the bid looks the same as
one that favours a sell at the ask, so one model serves both sides (`mirror`). Sizes and spreads are
measured against their own average over the last half hour. That makes stocks comparable and needs no
number from another day.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from markout.lob.fills import simulate
from markout.lob.imbalance import queue_imbalance
from markout.lob.l2 import match_cancels
from markout.lob.lobster import CLOSE, OPEN, TICK, Day, MsgType, load_day, state_index
from markout.lob.markouts import EVERY, Sample, after_fill, mid_at, sample_orders
from markout.lob.ofi import ofi_events
from markout.paths import PROCESSED

WINDOWS = (1.0, 10.0, 60.0)  # seconds of history the flow features cover
TRAILING = 1800.0  # seconds: how far back "typical" looks
LABELS = ("touch", "through", "l2", "fifo")
PULLED = ("touch-pulled", "fifo-pulled")  # the same orders, taken back when the quote moves
COLUMNS = (*LABELS, *PULLED)
MIXED = ("invented", "early")  # the real queue plus one of the two mistakes of touch fills, see `lesson`
MARK = 10.0  # seconds after the fill at which it is marked to the mid

EVENTS = 128  # messages the network reads
EVENT_COLUMNS = (
    "own side",
    "added",
    "cancelled",
    "traded",
    "traded hidden",
    "size",
    "distance",
    "age",
    "gap",
    "mid",
    "own best size",
    "opposite best size",
    "spread",
)
SCALE = 16.0  # events are stored as int8 sixteenths, so they reach from -7.9 to 7.9
FLIP = np.array([-1.0 if c in ("own side", "mid") else 1.0 for c in EVENT_COLUMNS], dtype=np.float32)
SWAP = np.arange(len(EVENT_COLUMNS))
SWAP[[10, 11]] = [11, 10]

CONTEXT = ("time of day", "tick in bps", "typical queue", "typical spread")
FEATURES = (
    "own queue",
    "opposite queue",
    "imbalance",
    "imbalance, 3 levels",
    "imbalance, 5 levels",
    "own depth behind",
    "opposite depth behind",
    "spread in ticks",
    "spread",
    "own gap",
    "opposite gap",
    "microprice",
    *(f"{name}, {w:g} s" for w in WINDOWS for name in ("order flow", "trade flow", "volume", "messages", "return")),
    "volatility, 60 s",
    "volatility, 300 s",
    "since last trade",
    "last trade",
    "since last move",
    "last move",
    *CONTEXT,
)


@dataclass(frozen=True)
class Orders:
    """Orders of one stock-day. Row k and row k + n / 2 are the buy and the sell of one decision."""

    side: np.ndarray  # (n,) +1 buy at the bid, -1 sell at the ask
    x: np.ndarray  # (n, features) float32
    events: np.ndarray  # (n / 2, EVENTS, event columns) int8, seen from the bid
    value: np.ndarray  # (n, COLUMNS) bps, 0 for an order that never fills
    filled: np.ndarray  # (n, COLUMNS) filled share of the order
    scale: np.ndarray  # (n,) the typical half-spread, bps

    def __len__(self) -> int:
        return len(self.side)


def mirror(events: np.ndarray) -> np.ndarray:
    """The same messages seen from the ask: sides and price moves change sign, the two queues swap."""
    return events[..., SWAP] * FLIP.astype(events.dtype)


def _signed_log(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log2(1 + np.abs(x))


def _trailing_mean(time: np.ndarray, x: np.ndarray, t: np.ndarray, i: np.ndarray, back: float) -> np.ndarray:
    """Time-weighted average of the state x over the `back` seconds before each t (from the open at the earliest)."""
    held = np.concatenate([[0.0], np.cumsum(x[:-1] * np.diff(time))])  # integral up to each message
    t0 = np.maximum(t - back, max(OPEN, time[0]))
    i0 = state_index(time, t0)

    def upto(at: np.ndarray, k: np.ndarray) -> np.ndarray:
        return held[k] + x[k] * (at - time[k])

    return (upto(t, i) - upto(t0, i0)) / (t - t0)


def resting_side(day: Day) -> np.ndarray:
    """The side of the resting order behind every message: +1 the bid, -1 the ask. NASDAQ marks every trade of a hidden
    order as a buy, so those are told by their price: below the middle a hidden buyer was hit, above it a hidden seller,
    and at the middle nobody can say (0). A displayed order that traded at a better price than it showed has an id, and
    its side is known."""
    m, b = day.messages, day.book
    before = np.maximum(np.arange(len(m)) - 1, 0)
    twice_mid = b.bid_price[before, 0] + b.ask_price[before, 0]
    nobody = (m.type == MsgType.HIDDEN) & (m.order_id == 0)
    return np.where(nobody, np.sign(twice_mid - 2 * m.price), m.direction).astype(np.int8)


def features(day: Day, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The hand-made inputs at times t: (len(t), 2, features), buys first, and the typical half-spread in bps."""
    m, b = day.messages, day.book
    time, i = m.time, state_index(m.time, t)
    bid, ask = b.bid_price[:, 0], b.ask_price[:, 0]
    mid, spread = (bid + ask) / (2 * TICK), (ask - bid) / TICK  # in ticks
    queue = _trailing_mean(time, (b.bid_size[:, 0] + b.ask_size[:, 0]) / 2, t, i, TRAILING)
    wide = _trailing_mean(time, spread.astype(np.float64), t, i, TRAILING)
    half = wide / 2

    trade, rested = (m.type == MsgType.EXECUTE) | (m.type == MsgType.HIDDEN), resting_side(day)
    bought = np.cumsum(np.where(trade, -rested * m.size, 0).astype(np.float64))  # + when buyers trade
    volume = np.cumsum(np.where(trade, m.size, 0).astype(np.float64))
    flow = np.cumsum(ofi_events(bid, b.bid_size[:, 0], ask, b.ask_size[:, 0]))
    step = np.diff(mid, prepend=mid[0])
    moved = np.cumsum(step**2)

    def last(mask: np.ndarray, sign: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Seconds since the last message in the mask, and its sign (an hour and 0 if there was none)."""
        at = np.flatnonzero(mask)
        k = np.searchsorted(at, i, side="right") - 1
        none, k = k < 0, np.maximum(k, 0)
        if not len(at):
            return np.full(len(t), 3600.0), np.zeros(len(t))
        return np.where(none, 3600.0, t - time[at[k]]), np.where(none, 0.0, np.sign(sign[at[k]]))

    traded_ago, traded_sign = last(trade, -rested)
    moved_ago, moved_sign = last(step != 0, step)
    then = {w: np.maximum(state_index(time, t - w), 0) for w in (*WINDOWS, 300.0)}

    def view(s: int) -> np.ndarray:
        own_px, own_sz, opp_px, opp_sz = (
            (b.bid_price, b.bid_size, b.ask_price, b.ask_size)
            if s > 0
            else (b.ask_price, b.ask_size, b.bid_price, b.bid_size)
        )
        own_px, own_sz, opp_px, opp_sz = own_px[i], own_sz[i], opp_px[i], opp_sz[i]
        imbalance = [queue_imbalance(own_sz[:, :k].sum(1), opp_sz[:, :k].sum(1)) for k in (1, 3, 5)]
        cols = [
            np.log2(own_sz[:, 0] / queue),
            np.log2(opp_sz[:, 0] / queue),
            *imbalance,
            np.log2(1 + own_sz[:, 1:5].sum(1) / queue),
            np.log2(1 + opp_sz[:, 1:5].sum(1) / queue),
            np.log2(spread[i]),
            np.log2(spread[i] / wide),
            np.log2(np.clip(np.abs(own_px[:, 0] - own_px[:, 1]) / TICK, 1, 1000)),
            np.log2(np.clip(np.abs(opp_px[:, 0] - opp_px[:, 1]) / TICK, 1, 1000)),
            imbalance[0] * spread[i] / wide,  # microprice minus mid, in typical half-spreads
        ]
        for w in WINDOWS:
            j = then[w]
            cols += [
                s * _signed_log((flow[i] - flow[j]) / queue),
                s * _signed_log((bought[i] - bought[j]) / queue),
                np.log2(1 + (volume[i] - volume[j]) / queue),
                np.log2(1.0 + i - j),
                s * _signed_log((mid[i] - mid[j]) / half),
            ]
        cols += [np.log2(1 + np.sqrt(moved[i] - moved[then[w]]) / half) for w in (60.0, 300.0)]
        cols += [np.log10(1e-4 + traded_ago), s * traded_sign, np.log10(1e-4 + moved_ago), s * moved_sign]
        cols += [(t - OPEN) / (CLOSE - OPEN), np.log2(1e4 / mid[i]), np.log2(queue), np.log2(wide)]
        return np.column_stack(cols).astype(np.float32)

    return np.stack([view(1), view(-1)], axis=1), half / mid[i] * 1e4


def event_windows(day: Day, t: np.ndarray, length: int = EVENTS) -> np.ndarray:
    """The last `length` messages before each t, seen from the bid: (len(t), length, columns), oldest first.
    Rows from before the start of the file are zero."""
    m, b = day.messages, day.book
    time, i = m.time, state_index(m.time, t)
    bid, ask = b.bid_price[:, 0], b.ask_price[:, 0]
    mid, spread = (bid + ask) / (2 * TICK), (ask - bid) / TICK
    queue = _trailing_mean(time, (b.bid_size[:, 0] + b.ask_size[:, 0]) / 2, t, i, TRAILING)
    wide = _trailing_mean(time, spread.astype(np.float64), t, i, TRAILING)

    before, rested = np.maximum(np.arange(len(m)) - 1, 0), resting_side(day)
    best = np.where(rested > 0, bid[before], ask[before])
    distance = rested * (best - m.price) / TICK  # behind the best price > 0, inside the spread < 0
    kind = [
        m.type == MsgType.SUBMIT,
        (m.type == MsgType.CANCEL) | (m.type == MsgType.DELETE),
        m.type == MsgType.EXECUTE,
        m.type == MsgType.HIDDEN,
    ]
    fixed = np.column_stack(
        [
            rested,
            *kind,
            np.log2(np.maximum(m.size, 1) / 100),
            _signed_log(distance),
            np.log10(1e-7 + np.diff(time, prepend=time[0])),
        ]
    ).astype(np.float32)
    at = i[:, None] + np.arange(1 - length, 1)
    real, at = at >= 0, np.maximum(at, 0)
    out = np.empty((len(t), length, len(EVENT_COLUMNS)), dtype=np.float32)
    out[..., :7] = fixed[at][..., :7]
    out[..., 7] = np.log10(1e-5 + t[:, None] - time[at])
    out[..., 8] = fixed[at][..., 7]
    out[..., 9] = (mid[at] - mid[i][:, None]) / (wide / 2)[:, None]
    out[..., 10] = np.log2(b.bid_size[at, 0] / queue[:, None])
    out[..., 11] = np.log2(b.ask_size[at, 0] / queue[:, None])
    out[..., 12] = np.log2(spread[at] / wide[:, None])
    out[~real] = 0.0
    return np.clip(np.rint(out * SCALE), -127, 127).astype(np.int8)


def lesson(value: np.ndarray, filled: np.ndarray, label: str) -> tuple[np.ndarray, np.ndarray]:
    """The value and the filled share of every order, as a model that learns from `label` is told.

    Touch fills make two mistakes: they fill orders the queue never reaches, and they fill the others too early. Two
    mixtures keep one mistake each. "invented" has the queue's fills, and touch fills for the orders the queue never
    reaches. "early" has touch fills for the orders the queue reaches as well, and nothing for the rest."""
    if label in COLUMNS:
        k = COLUMNS.index(label)
        return value[:, k], filled[:, k]
    if label not in MIXED:
        raise ValueError(f"no fills called {label!r}")
    touch, queue = LABELS.index("touch"), LABELS.index("fifo")
    reached = filled[:, queue] > 0
    told = np.where(reached == (label == "early"), touch, queue)  # the simulator that speaks for each order
    rows = np.arange(len(filled))
    return value[rows, told], filled[rows, told]


def outcomes(day: Day, s: Sample, label: str, engine: str = "auto") -> tuple[np.ndarray, np.ndarray]:
    """Under one fill model: the filled share of every order, and what the order was worth in bps."""
    m, o = day.messages, s.orders
    cancels = match_cancels(m, day.book, engine=engine) if label == "l2" else None
    f = simulate(m, day.book, o, label, engine, cancels=cancels)
    share, gain = f.filled_qty / o.size, np.nan_to_num(after_fill(day, o, f, MARK))
    return share, share * gain / mid_at(day, s.decision_time) * 1e4


def pulled(day: Day, s: Sample) -> Sample:
    """The same orders, each taken back as soon as the best price on its side is not its own any more: someone offers a
    better one, or the level is gone. Whatever trades in the same instant as that move still counts."""
    o, time, wait = s.orders, day.messages.time, s.orders.max_wait.copy()
    for side, best in ((1, day.book.bid_price[:, 0]), (-1, day.book.ask_price[:, 0])):
        z, moves = o.side == side, np.flatnonzero(np.diff(best)) + 1
        first = np.append(time[moves], np.inf)[np.searchsorted(moves, o.place_idx[z], side="right")]
        wait[z] = np.minimum(
            wait[z], first - time[o.place_idx[z]] + 5e-10
        )  # half a nanosecond: not before that message
    return replace(s, orders=replace(o, max_wait=wait))


def build(day: Day, engine: str = "auto", every: float = EVERY) -> Orders:
    """Every order of one stock-day with its inputs and labels, one decision every `every` seconds."""
    s = sample_orders(day, every=every)
    t = s.decision_time[: len(s.orders) // 2]
    x, half = features(day, t)
    marks = [outcomes(day, s, label, engine) for label in LABELS]
    marks += [outcomes(day, pulled(day, s), label.removesuffix("-pulled"), engine) for label in PULLED]
    return Orders(
        side=s.orders.side,
        x=np.concatenate([x[:, 0], x[:, 1]]),
        events=event_windows(day, t),
        value=np.column_stack([value for _, value in marks]),
        filled=np.column_stack([share for share, _ in marks]),
        scale=np.concatenate([half, half]),
    )


# ------------------------------------------------------------------------------------- on disk
STORE = PROCESSED / "learn"


def path(ticker: str, day: str | None) -> Path:
    return STORE / f"{day or '2012-06-21'}_{ticker}.npz"


def prepare(job: tuple[str, str | None]) -> Path:
    """Build one stock-day and save it (about 9 MB)."""
    ticker, day = job
    o, out = build(load_day(ticker, day)), path(ticker, day)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **{k: getattr(o, k) for k in Orders.__dataclass_fields__})
    return out


def load(ticker: str, day: str | None, messages: bool = True) -> Orders:
    """One stock-day from the disk. Without the messages it takes a tenth of the memory."""
    with np.load(path(ticker, day)) as f:
        parts = {k: f[k] for k in Orders.__dataclass_fields__ if messages or k != "events"}
    return Orders(**{"events": np.zeros((len(parts["side"]) // 2, 0, len(EVENT_COLUMNS)), np.int8), **parts})
