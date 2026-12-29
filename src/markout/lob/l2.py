"""Which order did a cancel remove? A guess from an aggregated (L2) feed.

An aggregated feed shows the size at each price and the trades, not the orders. When the size at
your price drops by 300 shares without a trade, somebody cancelled. Whether they stood in front of
you decides when you fill, and the feed does not say. The usual models answer with a rule of
position only: pro-rata, or a power of it (`l2_power` in `markout.lob.fills`).

The feed does show two things those rules leave out: how large every earlier addition was, and when
it came. Firoozye & Treleaven (2026, arXiv:2612.36065) use the first: a cancel whose size matches a
recent addition came from behind you. Their rule is `match_sizes`. `match_cancels` adds the second.

* A cancel nearly always removes a whole order. If 300 shares left, an order of 300 shares did; if
  nobody behind you added 300, the cancel was in front of you.
* Young orders are cancelled far more often than old ones. On order-level data (report 09) the rate
  falls from about 100 a second for an order one millisecond old to about one a minute at 40
  seconds, a little more slowly than 1 / age.

`match_cancels` keeps a guessed queue for every visible price, oldest order first.
For each cancel it draws one of the queued orders of exactly that size, with probability
proportional to 1 / (tau + age), and returns the message that added it. `simulate(..., "l2",
cancels=...)` then knows for each hypothetical order whether the cancel was in front or behind:

    from markout.lob.fills import simulate
    from markout.lob.l2 import match_cancels

    fills = simulate(day.messages, day.book, orders, "l2", cancels=match_cancels(day.messages, day.book))

A draw is one queue that fits the feed, not the most likely one: always blaming the youngest order
would put too many cancels behind you. Another `seed` gives another queue that fits as well, so the
spread over a few seeds shows how much an answer rests on what the feed hides.

There is a second draw for every cancel: the order it was if the first one is ruled out. It is for
orders of your own that really are in the feed (`Orders.in_feed`). You know yours is still resting,
so a cancel blamed on it was somebody else's.

The rules, in order, for a message at some side and price:

1. Shares on display that the guessed queue does not hold joined unseen (before the file starts, or
   while the price was outside the visible levels). They go to the front, as one block.
2. An addition joins at the back. A visible execution takes shares from the front.
3. A cancel of c shares removes an order of exactly c shares, drawn as above. If there is none, it
   comes out of the unseen block; if that is too small, it is part of a larger order, drawn the same
   way; if every order is smaller, the queue was misread, and the shares come off the front.
4. A price that leaves the visible levels is forgotten.

It needs a feed that sends one update per event. On a conflated feed (one snapshot every 100 ms,
say) several orders merge into one change, and sizes say much less.

Order ids are never read, nor whether a cancel was partial (LOBSTER types 2 and 3 are treated
alike): an aggregated feed has neither. `match_cancels_python` is the reference;
`cpp/match_cancels.cpp` returns the same array.
"""

from __future__ import annotations

import math

import numpy as np

from markout.lob.fills import _depth, cpp_available
from markout.lob.lobster import Book, Messages, MsgType

TAU = 0.1  # seconds; anything from 0.001 to 1 does about as well (report 09)
UNSEEN = -1  # the cancel came out of shares whose arrival the feed never showed
NO_CANCEL = -2  # this message is not a cancel

_MASK = (1 << 64) - 1
_GAMMA, _M1, _M2 = 0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB


def _uniform(seed: int, k: int) -> float:
    """SplitMix64 of (seed, k) in [0, 1): every draw has its own number, whatever happens elsewhere."""
    z = (seed * _M1 + (k + 1) * _GAMMA) & _MASK
    z = ((z ^ (z >> 30)) * _M1) & _MASK
    z = ((z ^ (z >> 27)) * _M2) & _MASK
    return ((z ^ (z >> 31)) >> 11) * 2.0**-53


def _take_front(queue: list[list], shares: int) -> None:
    while shares > 0 and queue:
        took = min(shares, queue[0][1])
        queue[0][1] -= took
        shares -= took
        if queue[0][1] == 0:
            del queue[0]


def _draw(queue: list[list], shares: int, t: float, tau: float, u: float, skip: int = -1) -> int:
    """Rule 3: the place in the guessed queue of the order a cancel removed, leaving `skip` out;
    -1 if every order is too small."""
    pool = [k for k, o in enumerate(queue) if o[1] == shares and o[0] != UNSEEN and k != skip]
    if not pool:
        if skip != 0 and queue and queue[0][0] == UNSEEN and queue[0][1] >= shares:
            return 0
        pool = [k for k, o in enumerate(queue) if o[1] > shares and k != skip]
    if not pool:
        return -1
    weights = [1.0 / (tau + max(0.0, t - queue[k][2])) for k in pool]
    total = 0.0
    for w in weights:  # not sum(): newer Pythons round it differently from C++
        total += w
    left = u * total
    for k, w in zip(pool, weights):
        left -= w
        if left < 0:
            return k
    return pool[-1]


def match_cancels_python(messages: Messages, book: Book, tau: float = TAU, seed: int = 0) -> np.ndarray:
    """Reference implementation of `match_cancels`."""
    _check(messages, book, tau, seed)
    T, TY, SZ, PX, DIR = (
        a.tolist() for a in (messages.time, messages.type, messages.size, messages.price, messages.direction)
    )
    sides = {1: (book.bid_price, book.bid_size), -1: (book.ask_price, book.ask_size)}
    last = {s: px[:, -1].tolist() for s, (px, _) in sides.items()}
    out = np.full((len(messages), 2), NO_CANCEL, dtype=np.int64)
    queues: dict[tuple[int, int], list[list]] = {}  # (side, price) -> [added by message, shares, time], oldest first
    for n in range(len(messages)):
        ty, key, shares = TY[n], (DIR[n], PX[n]), SZ[n]
        if ty in (MsgType.SUBMIT, MsgType.CANCEL, MsgType.DELETE, MsgType.EXECUTE) and key[0] in sides:
            queue = queues.setdefault(key, [])
            shown = _depth(*sides[key[0]], n - 1, key[1]) if n else 0
            known = sum(o[1] for o in queue)
            if known > shown:  # cannot happen on a consistent feed
                queue.clear()
                known = 0
            if shown > known:
                if queue and queue[0][0] == UNSEEN:
                    queue[0][1] += shown - known
                else:
                    queue.insert(0, [UNSEEN, shown - known, -math.inf])
            if ty == MsgType.SUBMIT:
                queue.append([n, shares, T[n]])
            elif ty == MsgType.EXECUTE:
                _take_front(queue, shares)
            else:
                out[n] = UNSEEN
                k = _draw(queue, shares, T[n], tau, _uniform(seed, 2 * n))
                if k < 0:
                    _take_front(queue, shares)
                else:
                    if queue[k][0] != UNSEEN:
                        other = _draw(queue, shares, T[n], tau, _uniform(seed, 2 * n + 1), skip=k)
                        out[n] = queue[k][0], (queue[other][0] if other >= 0 else UNSEEN)
                    queue[k][1] -= shares
                    if queue[k][1] == 0:
                        del queue[k]
            if not queue:
                del queues[key]
        for s, (px, _) in sides.items() if n else ():
            if s * last[s][n] > s * last[s][n - 1]:
                for price in px[n - 1][::-1].tolist():
                    if s * price >= s * last[s][n]:
                        break
                    queues.pop((s, price), None)
    return out


def match_cancels(messages: Messages, book: Book, tau: float = TAU, seed: int = 0, engine: str = "auto") -> np.ndarray:
    """Two guesses for each message, shape (messages, 2): the message whose addition this cancel undoes,
    and the one it is if the first is ruled out. `UNSEEN` (-1): out of shares that joined unseen;
    `NO_CANCEL` (-2): the message is not a cancel.

    `tau` (seconds) keeps the age rule finite for brand-new orders; `seed` picks the draw. `engine` is
    "python" (the reference), "cpp", or "auto"."""
    if engine == "auto":
        engine = "cpp" if cpp_available() else "python"
    if engine == "python":
        return match_cancels_python(messages, book, tau, seed)
    if engine != "cpp":
        raise ValueError("engine must be 'auto', 'python' or 'cpp'")
    from markout.lob import _queue_sim

    _check(messages, book, tau, seed)
    return _queue_sim.match_cancels(
        messages.time,
        messages.type,
        messages.size,
        messages.price,
        messages.direction,
        book.bid_price,
        book.bid_size,
        book.ask_price,
        book.ask_size,
        tau,
        seed,
    )


def match_sizes(messages: Messages, last: int | None = 32) -> np.ndarray:
    """The size-match rule of Firoozye & Treleaven (2026, arXiv:2612.36065), as input for `simulate`: a cancel
    of c shares undoes the youngest addition of exactly c shares at its price that no cancel has undone yet,
    provided that it is one of the `last` additions there; otherwise `UNSEEN`. Seen from a resting order, a
    cancel is then "matched" (behind us) if and only if one of the last additions since it joined had that size.

    Their rule takes a constant share of a cancel from ahead of us in each case, 2.5% when matched and 95.3%
    when not (fitted on AAPL, August 2026): pass them as `simulate(..., split=(0.025, 0.953))`."""
    out = np.full(len(messages), NO_CANCEL, dtype=np.int64)
    add = messages.type == MsgType.SUBMIT
    cancel = (messages.type == MsgType.CANCEL) | (messages.type == MsgType.DELETE)
    out[cancel] = UNSEEN
    n = np.flatnonzero(add | cancel)
    # a stack for every (side, price, size): additions push, cancels pop the youngest
    group, order = _groups(messages.direction[n], messages.price[n], messages.size[n])
    n = n[order]
    step = np.where(add[n], 1, -1)
    first = np.diff(group, prepend=-1) > 0
    total = np.cumsum(step)
    total -= (total - step)[first][group]  # additions minus cancels so far, within the group
    apart = 2 * len(n) + 2  # keeps the running minimum of one group out of the next
    low = np.minimum(np.minimum.accumulate(total - group * apart) + group * apart, 0)
    depth = total - low  # a cancel on an empty stack changes nothing
    before = np.where(first, 0, np.roll(low, 1))
    level = np.where(step > 0, depth, depth + 1)
    kept = np.flatnonzero((step > 0) | (total >= before))
    kept = kept[np.lexsort((n[kept], level[kept], group[kept]))]  # each pop now follows its push
    pop = np.flatnonzero(step[kept] < 0)
    undoing, undone = n[kept[pop]], n[kept[pop - 1]]
    recent = True if last is None else _joined_since(messages, undone, undoing) < last
    out[undoing] = np.where(recent, undone, UNSEEN)
    return np.column_stack([out, np.where(out == NO_CANCEL, NO_CANCEL, UNSEEN)])


def _groups(*columns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Group numbers of rows with equal columns, and the order that puts them side by side (stable)."""
    order = np.lexsort(columns[::-1])
    new = np.zeros(len(order), dtype=bool)
    for c in columns:
        new[1:] |= c[order][1:] != c[order][:-1]
    return np.cumsum(new), order


def _joined_since(messages: Messages, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """How many additions joined the price of addition `a` after it and before message `b`."""
    n = np.flatnonzero(messages.type == MsgType.SUBMIT)
    group, order = _groups(messages.direction[n], messages.price[n])
    n = n[order]
    key = group * (len(messages) + 1) + n  # increasing
    at = np.empty(len(messages), dtype=np.int64)
    at[n] = np.arange(len(n))
    at = at[a]
    return np.searchsorted(key, group[at] * (len(messages) + 1) + b) - at - 1


def true_cancels(messages: Messages) -> np.ndarray:
    """The answer `match_cancels` is guessing, read from the order ids. Same shape, with both columns
    equal, and `UNSEEN` where the order's submission is not in the file."""
    added = np.flatnonzero(messages.type == MsgType.SUBMIT)
    ids = messages.order_id[added]
    order = np.argsort(ids, kind="stable")
    ids, added = ids[order], added[order]
    is_cancel = (messages.type == MsgType.CANCEL) | (messages.type == MsgType.DELETE)
    out = np.full(len(messages), NO_CANCEL, dtype=np.int64)
    out[is_cancel] = UNSEEN
    if len(ids):
        wanted = messages.order_id[is_cancel]
        at = np.minimum(np.searchsorted(ids, wanted), len(ids) - 1)
        out[is_cancel] = np.where(ids[at] == wanted, added[at], UNSEEN)
    return np.column_stack([out, out])


def _check(messages: Messages, book: Book, tau: float, seed: int) -> None:
    if not 0 < tau < math.inf:  # also catches NaN
        raise ValueError("tau must be a positive number of seconds")
    if not 0 <= seed < 1 << 63:
        raise ValueError("seed must be a non-negative integer below 2**63")
    if len(book) != len(messages):
        raise ValueError("book and messages must be row-aligned")
