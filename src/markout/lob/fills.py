"""Fill simulator for hypothetical passive limit orders replayed against a LOBSTER day.

A hypothetical order is (placement message index, side, limit price, size, max wait).
It is placed right after message `place_idx`, so it sees the book row `place_idx` and
every later message. Our orders never enter the real book: each one is evaluated as if
it were the only extra order, independently of the others, and it has no impact on
anyone else's behaviour (the main limitation of any replay).

Three fill models, from optimistic to pessimistic, and an L2-only one:

* ``touch``: filled as soon as any trade (visible or hidden) prints at our price.
* ``fifo``: price-time priority, rebuilt from order ids.
    1. at placement we queue behind the displayed depth at our price (``queue_ahead``);
    2. orders submitted at our price afterwards sit behind us (their ids are tracked);
    3. a partial cancel or delete of any other id at our price shrinks the queue ahead;
    4. a visible execution (type 4) at our price is read by order id. If the order was ahead
       of us, the queue ahead shrinks. If it joined behind us, the trade got past our place in
       the queue: with nobody ahead it fills us, for the shares it took;
    5. if shares are still ahead when an order behind us trades, one of two things happened.
       Either one aggressive order swept the level and its prints came out of queue order:
       they all carry the same timestamp, so once the queue ahead is gone within that
       timestamp, those shares fill us. Or that order had a priority the feed does not show:
       then nothing happens to us (report 09 counts both cases). Versions before 1.2 took
       such a trade out of the queue ahead, which moved us up a little too fast;
    6. Nasdaq trades displayed orders before hidden ones at the same price. So once every
       displayed order at our price has gone, a hidden execution (type 5) there would have
       met us first, and it fills us for its shares. While displayed shares still stand at
       our price it says nothing about our side of the book: a hidden order from the other
       side took the trade, and we stay where we are. Versions before 1.2 ignored both. (A
       midpoint order would have moved with our quote, but the feed does not mark those.)
* ``through``: filled only when the market trades *through* our price. This is the
  "always last in line" model: every other order at our price, even hidden ones and ones
  that arrive later, is assumed to trade first, so only an aggressor who exhausts the
  level and keeps going reaches us, and the data show that as a print strictly beyond
  our price (or an opposite order at it). We deliberately do not also fill when
  an execution merely empties our level: when an aggressor clears the level exactly,
  FIFO leaves us first in line but unfilled, so that trigger would make the
  "pessimistic" model fill more often than FIFO (it did, for the three small-tick
  stocks, in a first version). Without it, fills nest by construction:
  through <= fifo <= touch (tested).
* ``l2``: what a backtester sees with aggregated depth only (L2: the size at each price,
  and the trades), as most must. It never reads order ids. We start behind the displayed
  depth; new orders at our price join behind us; a visible execution at our price takes
  the queue ahead first (price-time priority is public), and a hidden one counts once the
  displayed level is empty, as in ``fifo``. A cancel or delete at our price
  could be anywhere in the queue, so it shrinks the shares ahead and behind in proportion
  to their sizes (the pro-rata assumption). Fills are whole shares (rounded down, after
  allowing for rounding error: see ``DUST``). How
  far this lands from ``fifo``, which knows where every cancel was, is what an L2
  backtest gets wrong. ``l2_power`` = n changes the split: a cancel takes the fraction
  (ahead / total) ** n of its size from the queue ahead. n = 1 is pro-rata; a larger n puts
  more of every cancel behind us; n = inf puts all of it there until nobody is left behind.
  This is the third power model of hftbacktest. A better answer uses what the feed also shows,
  the size and age of every earlier addition: pass ``cancels=match_cancels(messages, book)``
  (``markout.lob.l2``) and each cancel is taken from ahead of us or from behind us according to
  when the order it most plausibly removed had joined. Report 09 compares them. An order that
  really is in the data (``Orders.in_feed``) gets one more fact, which its owner would know: it
  is still resting, so its shares are not queued behind it and no cancel is blamed on it.

Rules shared by every model:

* Whoever goes past our price would have had to trade with us first: a trade strictly
  beyond it (below a buy limit, above a sell limit), or a new order from the other side
  at our price or beyond. Those shares fill us, and no more than those: where 7 shares of
  a $2,000 stock go past an order for 100, 7 are filled and 93 keep waiting, now first in
  line. The touch model alone fills the whole order, as the backtests it stands for do.
  Versions before 1.2 filled it whole in every model, which was too kind to the stocks
  that trade in small lots (report 07 counts them).
* Fills are at our limit price (we are the passive side).
* The order is cancelled once more than ``max_wait`` seconds have passed since the
  placement message (``timeout``), or when its price leaves the 10 visible levels
  (``level_exit``): LOBSTER records no messages beyond level 10, so the queue can no
  longer be tracked. A halt message ends every live order (``halt``).
* An order that would cross the book at placement, or that is placed outside the
  visible levels, is ``rejected`` and never becomes active.

Order of operations for message n: (1) expire orders whose deadline is before
time[n]; (2) apply message n; (3) check the book row n for level exits;
(4) activate the orders placed at n. Each order's outcome depends only on its own
parameters and the message stream, so the processing order of concurrent orders
cannot change the result. That makes the algorithm straightforward to port (see
``cpp/queue_sim.cpp``) and to test for bit-identical output.

``simulate(..., engine="python")`` is the readable reference below; ``engine="cpp"``
runs the C++17 port; ``"auto"`` uses C++ when the extension is built.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from enum import IntEnum

import numpy as np
import pandas as pd

from markout.lob.lobster import Book, Day, Messages, MsgType

MODELS: tuple[str, ...] = ("touch", "fifo", "through")  # the three nested models of report 02
ALL_MODELS: tuple[str, ...] = (*MODELS, "l2")
MODEL_CODE = {name: k for k, name in enumerate(ALL_MODELS)}
DUST = 1e-6  # shares; the L2 estimate of an empty queue can be 1e-14, which must not turn a fill of 100 into 99


class End(IntEnum):
    ACTIVE = 0  # internal only; never in the output
    FILLED = 1
    TIMEOUT = 2
    LEVEL_EXIT = 3
    HALT = 4
    END_OF_DATA = 5
    REJECTED = 6


END_NAMES = {e.value: e.name.lower() for e in End}


@dataclass(frozen=True)
class Orders:
    """Hypothetical orders as a struct of arrays."""

    place_idx: np.ndarray  # int64, index of the message after which the order is placed
    side: np.ndarray  # int8, +1 buy, -1 sell
    price: np.ndarray  # int64, limit price in LOBSTER units (dollars x 10^4)
    size: np.ndarray  # int64, shares
    max_wait: np.ndarray  # float64, seconds after time[place_idx]
    in_feed: np.ndarray | None = None  # bool; True: a real order, submitted by message place_idx + 1

    def __len__(self) -> int:
        return len(self.place_idx)

    @staticmethod
    def make(place_idx, side, price, size=100, max_wait=60.0, in_feed=False) -> Orders:
        place_idx = np.asarray(place_idx, dtype=np.int64)
        k = len(place_idx)
        return Orders(
            place_idx=place_idx,
            side=np.broadcast_to(np.asarray(side, dtype=np.int8), (k,)).copy(),
            price=np.broadcast_to(np.asarray(price, dtype=np.int64), (k,)).copy(),
            size=np.broadcast_to(np.asarray(size, dtype=np.int64), (k,)).copy(),
            max_wait=np.broadcast_to(np.asarray(max_wait, dtype=np.float64), (k,)).copy(),
            in_feed=np.broadcast_to(np.asarray(in_feed, dtype=bool), (k,)).copy(),
        )

    def own_message(self) -> np.ndarray:
        """The message that submitted each order, for the orders that are in the data; -9 for the others."""
        if self.in_feed is None:
            return np.full(len(self), -9, dtype=np.int64)
        return np.where(self.in_feed, self.place_idx + 1, -9)


@dataclass(frozen=True)
class Fills:
    """One row per order for one fill model (same order as the input orders)."""

    filled_qty: np.ndarray  # int64
    fill_idx: np.ndarray  # int64, message of the last fill (-1 if none)
    fill_time: np.ndarray  # float64, time of the last fill (NaN if none)
    fill_price: np.ndarray  # int64, our limit price if anything filled, else 0
    end_idx: np.ndarray  # int64, last message the order was alive for
    end_time: np.ndarray  # float64, when it ended (the deadline for a timeout)
    end_reason: np.ndarray  # int8, End
    queue_ahead: np.ndarray  # int64, displayed depth ahead of us at placement
    # an order can be filled in several pieces; one row per piece, in the order of the messages
    part_order: np.ndarray  # int64, which order
    part_qty: np.ndarray  # int64, shares
    part_idx: np.ndarray  # int64, the message that brought them

    FIELDS = ("filled_qty", "fill_idx", "fill_time", "fill_price", "end_idx", "end_time", "end_reason", "queue_ahead")
    PARTS = ("part_order", "part_qty", "part_idx")

    def __len__(self) -> int:
        return len(self.filled_qty)

    def equals(self, other: Fills) -> bool:
        """Bit-for-bit equality of every field (NaN == NaN)."""
        for f in (*self.FIELDS, *self.PARTS):
            a, b = getattr(self, f), getattr(other, f)
            if a.dtype != b.dtype or a.shape != b.shape:
                return False
            if a.dtype.kind == "f":
                if not np.array_equal(a.view(np.int64), b.view(np.int64)):
                    return False
            elif not np.array_equal(a, b):
                return False
        return True


# --------------------------------------------------------------------------- reference


def _validate(
    messages: Messages,
    book: Book,
    orders: Orders,
    model: str,
    l2_power: float,
    cancels: np.ndarray | None,
    split: tuple[float, float],
) -> None:
    if model not in MODEL_CODE:
        raise ValueError(f"model must be one of {ALL_MODELS}")
    if not l2_power > 0:  # also catches NaN
        raise ValueError("l2_power must be positive (1 = pro-rata, inf = every cancel behind us)")
    if cancels is not None and model != "l2":
        raise ValueError("cancels (from match_cancels) only apply to the l2 model")
    if cancels is not None and np.shape(cancels) != (len(messages), 2):
        raise ValueError("cancels needs one row of two guesses per message")
    if not all(0 <= p <= 1 for p in split):
        raise ValueError("split needs two shares between 0 and 1")
    if len(book) != len(messages):
        raise ValueError("book and messages must be row-aligned")
    if len(orders) and (orders.place_idx.min() < 0 or orders.place_idx.max() >= len(messages)):
        raise ValueError("place_idx out of range")
    if len(orders) and not np.all(np.isin(orders.side, (-1, 1))):
        raise ValueError("side must be +1 (buy) or -1 (sell)")


def _depth(prices: np.ndarray, sizes: np.ndarray, n: int, price: int) -> int:
    """Displayed size at `price` in book row n (0 if the price is not a level)."""
    row = prices[n]
    for k in range(row.shape[0]):
        if row[k] == price:
            return int(sizes[n, k])
    return 0


def simulate_python(
    messages: Messages,
    book: Book,
    orders: Orders,
    model: str,
    l2_power: float = 1.0,
    cancels: np.ndarray | None = None,
    split: tuple[float, float] = (0.0, 1.0),
) -> Fills:
    """Reference implementation: one sequential pass over the messages."""
    _validate(messages, book, orders, model, l2_power, cancels, split)
    fifo, touch, l2 = model == "fifo", model == "touch", model == "l2"
    n_msg, k_ord = len(messages), len(orders)

    # Python lists index much faster than NumPy scalars inside a loop.
    T = messages.time.tolist()
    TY = messages.type.tolist()
    OID = messages.order_id.tolist()
    SZ = messages.size.tolist()
    PX = messages.price.tolist()
    DIR = messages.direction.tolist()
    undoes = None if cancels is None else np.asarray(cancels).tolist()
    best_bid = book.bid_price[:, 0].tolist()
    best_ask = book.ask_price[:, 0].tolist()
    last_bid = book.bid_price[:, -1].tolist()
    last_ask = book.ask_price[:, -1].tolist()

    place = orders.place_idx.tolist()
    side = orders.side.tolist()
    price = orders.price.tolist()
    remaining = orders.size.tolist()
    max_wait = orders.max_wait.tolist()
    own = orders.own_message().tolist()

    filled = [0] * k_ord
    fill_idx = [-1] * k_ord
    fill_time = [math.nan] * k_ord
    end_idx = [-1] * k_ord
    end_time = [math.nan] * k_ord
    reason = [int(End.ACTIVE)] * k_ord
    queue0 = [0] * k_ord
    ahead = [0] * k_ord  # FIFO: displayed shares still ahead of us
    behind: list[set[int]] = [set() for _ in range(k_ord)]  # FIFO: ids that joined our level after us
    passed = [0] * k_ord  # FIFO: shares behind us that traded at time passed_at with a queue still ahead
    passed_at = [math.nan] * k_ord
    ahead2 = [0.0] * k_ord  # L2: estimated shares ahead of us
    behind2 = [0.0] * k_ord  # L2: estimated shares behind us
    deadline = [0.0] * k_ord
    parts: list[tuple[int, int, int]] = []  # (order, shares, message)

    # live orders by side and price: {price: [order indices]}
    live: dict[int, dict[int, list[int]]] = {1: {}, -1: {}}
    heap: list[tuple[float, int]] = []  # (deadline, order) for timeouts

    def finish(j: int, why: End, n: int, when: float) -> None:
        reason[j] = int(why)
        end_idx[j] = n
        end_time[j] = when
        level = live[side[j]]
        level[price[j]].remove(j)
        if not level[price[j]]:
            del level[price[j]]

    def fill(j: int, qty: int, n: int) -> None:
        qty = min(qty, remaining[j])
        if qty <= 0:
            return
        remaining[j] -= qty
        filled[j] += qty
        parts.append((j, qty, n))
        fill_idx[j] = n
        fill_time[j] = T[n]
        if remaining[j] == 0:
            finish(j, End.FILLED, n, T[n])

    def fill_past(s: int, prices: list[int], n: int) -> None:
        """Message n went past these prices of our side s: its shares would have met us first. Nobody else is left there,
        so what remains of the order is first in line (the order-level queue knows that already, the L2 guess may not)."""
        for q in prices:
            for j in list(live[s][q]):
                ahead2[j] = behind2[j] = 0.0
                fill(j, remaining[j] if touch else SZ[n], n)

    order_of = sorted(range(k_ord), key=lambda j: (place[j], j))
    ptr = 0
    start = place[order_of[0]] if k_ord else n_msg
    for n in range(max(start, 0), n_msg):
        tn = T[n]
        # (1) timeouts: deadline strictly before this message
        while heap and heap[0][0] < tn:
            dl, j = heapq.heappop(heap)
            if reason[j] == End.ACTIVE:
                finish(j, End.TIMEOUT, n - 1, dl)

        # (2) the message itself
        ty = TY[n]
        if ty == MsgType.HALT:
            for lv in (live[1], live[-1]):
                for j in [j for js in lv.values() for j in js]:
                    finish(j, End.HALT, n, tn)
        elif live[1] or live[-1]:
            d, p = DIR[n], PX[n]
            at = live[d].get(p) if d in live else None
            if ty == MsgType.SUBMIT:
                # a new order from the other side at our price or beyond: every model
                if d in live:
                    fill_past(-d, sorted(q for q in live[-d] if (q - p) * d <= 0), n)
                if fifo and at:
                    for j in at:
                        behind[j].add(OID[n])
                elif l2 and at:
                    for j in at:
                        if n != own[j]:
                            behind2[j] += float(SZ[n])
            elif ty == MsgType.CANCEL or ty == MsgType.DELETE:
                if fifo and at:
                    oid, s = OID[n], SZ[n]
                    for j in at:
                        if oid in behind[j]:
                            if ty == MsgType.DELETE:
                                behind[j].discard(oid)
                        else:
                            ahead[j] = max(0, ahead[j] - s)
                elif l2 and at and undoes is not None:
                    c = float(SZ[n])
                    guess, otherwise = undoes[n]
                    for j in at:  # ahead of us unless the order it undoes joined after us
                        who = guess if guess != own[j] else otherwise
                        if who == own[j]:
                            continue
                        from_ahead = c * (split[0] if who > place[j] else split[1])
                        a, b = ahead2[j] - from_ahead, behind2[j] - (c - from_ahead)
                        ahead2[j] = max(0.0, a + min(b, 0.0))
                        behind2[j] = max(0.0, b + min(a, 0.0))
                elif l2 and at:
                    c = float(SZ[n])
                    for j in at:
                        a, b = ahead2[j], behind2[j]
                        tot = a + b
                        if tot > 0:
                            from_ahead = c * math.pow(a / tot, l2_power)
                            left = b - (c - from_ahead)  # below 0: more than was behind us
                            ahead2[j] = max(0.0, a - from_ahead + min(left, 0.0))
                            behind2[j] = max(0.0, left)
            elif ty == MsgType.EXECUTE or ty == MsgType.HIDDEN:
                # trades at our price (the through model ignores them)
                if touch:
                    for lv in (live[1], live[-1]):
                        for j in list(lv.get(p, ())):
                            fill(j, remaining[j], n)
                elif fifo and at and ty == MsgType.EXECUTE:
                    oid, x = OID[n], SZ[n]
                    for j in list(at):
                        if oid not in behind[j]:
                            ahead[j] = max(0, ahead[j] - x)
                            if ahead[j] == 0 and passed[j] > 0 and passed_at[j] == tn:
                                qty, passed[j] = passed[j], 0
                                fill(j, qty, n)
                        elif ahead[j] == 0:
                            fill(j, x, n)
                        else:
                            passed[j] = x + (passed[j] if passed_at[j] == tn else 0)
                            passed_at[j] = tn
                elif l2 and at and ty == MsgType.EXECUTE:
                    for j in list(at):
                        xf = float(SZ[n])
                        took = min(ahead2[j], xf)
                        ahead2[j] -= took
                        q_fill = math.floor(xf - took + DUST)
                        if q_fill > 0:
                            fill(j, q_fill, n)
                # trades strictly through our price: every model. A visible trade went past the resting side it hit.
                # A hidden one may have hit either side (the feed no longer says), and it cannot be past both. A hidden
                # trade at our price counts as well once no displayed order is left there: we would be the only one
                hidden = ty == MsgType.HIDDEN
                if d == 1 or hidden:
                    alone = hidden and (fifo or l2) and best_bid[n - 1] < p
                    fill_past(1, sorted(q for q in live[1] if q > p or (alone and q == p)), n)
                if d == -1 or hidden:
                    alone = hidden and (fifo or l2) and best_ask[n - 1] > p
                    fill_past(-1, sorted(q for q in live[-1] if q < p or (alone and q == p)), n)

        # (3) book row n: our level leaving view
        if live[1]:
            lb = last_bid[n]
            for q in [q for q in live[1] if q < lb]:
                for j in list(live[1][q]):
                    finish(j, End.LEVEL_EXIT, n, tn)
        if live[-1]:
            la = last_ask[n]
            for q in [q for q in live[-1] if q > la]:
                for j in list(live[-1][q]):
                    finish(j, End.LEVEL_EXIT, n, tn)

        # (4) activate orders placed after message n
        while ptr < k_ord and place[order_of[ptr]] == n:
            j = order_of[ptr]
            ptr += 1
            s, q = side[j], price[j]
            if s > 0:
                queue0[j] = _depth(book.bid_price, book.bid_size, n, q)
                bad = q >= best_ask[n] or q < last_bid[n]
            else:
                queue0[j] = _depth(book.ask_price, book.ask_size, n, q)
                bad = q <= best_bid[n] or q > last_ask[n]
            if bad or remaining[j] <= 0:
                reason[j], end_idx[j], end_time[j] = int(End.REJECTED), n, tn
                continue
            ahead[j] = queue0[j]
            ahead2[j], behind2[j] = float(queue0[j]), 0.0
            deadline[j] = tn + max_wait[j]
            live[s].setdefault(q, []).append(j)
            heapq.heappush(heap, (deadline[j], j))
        if ptr == k_ord and not live[1] and not live[-1]:
            break

    # orders still alive when the data run out
    for lv in (live[1], live[-1]):
        for j in [j for js in lv.values() for j in js]:
            finish(j, End.END_OF_DATA, n_msg - 1, T[n_msg - 1])

    filled_arr = np.array(filled, dtype=np.int64)
    pieces = np.array(parts, dtype=np.int64).reshape(-1, 3)
    return Fills(
        filled_qty=filled_arr,
        fill_idx=np.array(fill_idx, dtype=np.int64),
        fill_time=np.array(fill_time, dtype=np.float64),
        fill_price=np.where(filled_arr > 0, orders.price, 0).astype(np.int64),
        end_idx=np.array(end_idx, dtype=np.int64),
        end_time=np.array(end_time, dtype=np.float64),
        end_reason=np.array(reason, dtype=np.int8),
        queue_ahead=np.array(queue0, dtype=np.int64),
        part_order=pieces[:, 0].copy(),
        part_qty=pieces[:, 1].copy(),
        part_idx=pieces[:, 2].copy(),
    )


# --------------------------------------------------------------------------- dispatch


def cpp_available() -> bool:
    try:
        from markout.lob import _queue_sim  # noqa: F401
    except ImportError:
        return False
    return True


def simulate_cpp(
    messages: Messages,
    book: Book,
    orders: Orders,
    model: str,
    l2_power: float = 1.0,
    cancels: np.ndarray | None = None,
    split: tuple[float, float] = (0.0, 1.0),
) -> Fills:
    from markout.lob import _queue_sim

    _validate(messages, book, orders, model, l2_power, cancels, split)
    out = _queue_sim.simulate(
        messages.time,
        messages.type,
        messages.order_id,
        messages.size,
        messages.price,
        messages.direction,
        book.bid_price,
        book.bid_size,
        book.ask_price,
        book.ask_size,
        orders.place_idx,
        orders.side,
        orders.price,
        orders.size,
        orders.max_wait,
        orders.own_message(),
        MODEL_CODE[model],
        l2_power,
        cancels,
        *split,
    )
    return Fills(**{f: out[f] for f in (*Fills.FIELDS, *Fills.PARTS)})


def simulate(
    messages: Messages,
    book: Book,
    orders: Orders,
    model: str = "fifo",
    engine: str = "auto",
    l2_power: float = 1.0,
    cancels: np.ndarray | None = None,
    split: tuple[float, float] = (0.0, 1.0),
) -> Fills:
    """Run one fill model. engine: "python" (reference), "cpp", or "auto". `l2_power` and `cancels` say how
    the "l2" model places a cancel in the queue; with `cancels` (from `l2.match_cancels`) the power is not used.
    `split` is for matches to be taken with a grain of salt: the share of a cancel that leaves the queue ahead of
    us when the matched order joined after us, and when it joined before."""
    if engine == "auto":
        engine = "cpp" if cpp_available() else "python"
    if engine == "python":
        return simulate_python(messages, book, orders, model, l2_power, cancels, split)
    if engine == "cpp":
        return simulate_cpp(messages, book, orders, model, l2_power, cancels, split)
    raise ValueError("engine must be 'auto', 'python' or 'cpp'")


def simulate_all(day: Day, orders: Orders, models: tuple[str, ...] = MODELS, engine: str = "auto") -> pd.DataFrame:
    """One row per order and model: order fields plus fill results."""
    frames = []
    for model in models:
        f = simulate(day.messages, day.book, orders, model, engine)
        frames.append(
            pd.DataFrame(
                {
                    "order": np.arange(len(orders)),
                    "model": model,
                    "place_idx": orders.place_idx,
                    "side": orders.side,
                    "price": orders.price,
                    "size": orders.size,
                    **{name: getattr(f, name) for name in Fills.FIELDS},
                }
            )
        )
    df = pd.concat(frames, ignore_index=True)
    df["end_reason_name"] = df["end_reason"].map(END_NAMES)
    return df
