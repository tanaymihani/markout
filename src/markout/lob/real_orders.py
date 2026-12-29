"""Study 09: do the fill models agree with orders that really existed?

Reports 02, 07 and 08 ask what would have happened to orders nobody sent, so the only yardstick
there is the most careful simulator. NASDAQ's feed allows a harder test. Every displayed order has
an id, so its fate is on record: when it joined, what it traded, when it was pulled.

* `joined_best` finds the real orders that joined the best quote.
* `clones` puts a hypothetical copy of each one right in front of it: same side, price and size,
  placed one message earlier, pulled when the real one was. The copy has the real order's place in
  the queue and takes nothing from anyone, so a correct queue model must give it the same fate.
  In a strict price-time queue that is exact (tested on synthetic streams).
* The models that see aggregated depth only are run at several settings (`l2_power`, the size-match
  rule of Firoozye & Treleaven, and the size and age rule of `markout.lob.l2`) and judged twice: on
  the real orders, and against the order-level queue on the hypothetical orders of reports 07 and 08.
* `queue_order` walks the queues themselves. It counts the executions that did not go to the first
  order in line, and records where in the queue cancels come from. `raw_out_of_turn` repeats the
  count on the exchange's own file, which also says why.

    python -m markout.lob.real_orders            # -> reports/09_real_orders.md
    python -m markout.lob.real_orders --raw      # also rerun the check on the raw feed (needs the ITCH files)
"""

from __future__ import annotations

import argparse
import math
import struct
import time
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import pandas as pd

from markout import plotting as mp
from markout import reporting as R
from markout import results
from markout.evaluation.days import jackknife_ci, mean_ci
from markout.lob import itch, lobster
from markout.lob.facts import compute_facts
from markout.lob.fills import End, Fills, Orders, cpp_available, simulate
from markout.lob.l2 import TAU, match_cancels, match_sizes, true_cancels
from markout.lob.lobster import SESSION, Day, Messages, MsgType
from markout.lob.markouts import after_fill, sample_orders
from markout.lob.multiday import TICKERS

NAME = "real_orders"
MAX_LIFE = 60.0  # seconds: as long as the hypothetical orders of reports 02, 07 and 08 may rest
SAMPLE = 8_000  # orders per stock-day and fate
OLD_SAMPLE = 2_000  # the same for orders that lived longer than MAX_LIFE
POWERS = (0.5, 1.0, 2.0, 3.0, 5.0, math.inf)
TAUS = (1e-9, 0.01, 0.1, 1.0)  # seconds; 1 ns is one step of the feed's clock, so in effect no scale at all
H = 10.0  # markout horizon, seconds
GRID = np.linspace(0.0, 1.0, 21)  # where the cancel-position curve is evaluated
AGES = 10.0 ** np.arange(-3, 2, 0.25)  # edges of the age bins, 1 ms to 56 s
POSITION_EVERY = 10  # one cancel in this many is placed in its queue (the walk is slow)
RAW = (("2019-01-30", "INTC"), ("2021-08-13", "MU"))  # stock-days checked against the raw feed
RAW_UNTIL = 11 * 3600.0  # up to 11:00, a minute per file

# name -> (fill model, l2_power, where the cancels come from: None, a tau or a name in `cell`, their split)
WHOLE = (0.0, 1.0)
ALL_SIZES = "size=0/1, no limit"  # the size match with a memory for every addition, not only the last 32
SPLITS = tuple((matched, not_matched) for matched in (0.0, 0.025, 0.05) for not_matched in (0.9, 0.953, 1.0))
MODELS: dict[str, tuple[str, float, float | str | None, tuple[float, float]]] = {
    "touch": ("touch", 1.0, None, WHOLE),
    "fifo": ("fifo", 1.0, None, WHOLE),
    "through": ("through", 1.0, None, WHOLE),
    **{f"n={p:g}": ("l2", p, None, WHOLE) for p in POWERS},
    **{f"size={a:g}/{b:g}": ("l2", 1.0, "sizes", (a, b)) for a, b in SPLITS},
    ALL_SIZES: ("l2", 1.0, "all sizes", WHOLE),
    **{f"tau={t:g}": ("l2", 1.0, t, WHOLE) for t in TAUS},
    "known": ("l2", 1.0, "ids", WHOLE),
}
L2 = tuple(k for k, v in MODELS.items() if v[0] == "l2")
POWER_KEYS = tuple(f"n={p:g}" for p in POWERS)
SIZE_KEYS = tuple(f"size={a:g}/{b:g}" for a, b in SPLITS)
MATCHED = f"tau={TAU:g}"
PUBLISHED, PLAIN = "size=0.025/0.953", "size=0/1"  # the constants of the paper, and none
SHOWN = (*POWER_KEYS, PUBLISHED, PLAIN, ALL_SIZES, *(f"tau={t:g}" for t in TAUS), "known")
OLD_KEYS = ("touch", "fifo", "n=1", "n=3", PLAIN, ALL_SIZES, MATCHED)  # also tested on the orders that lived longer
COUNTS = ("traded", "untraded", "says_filled", "exact", "missed", "false")


# --------------------------------------------------------------------- real orders and their copies
def improved(m: Messages) -> np.ndarray:
    """The rows where an order left its level because it traded at a better price than it showed."""
    return np.zeros(len(m), bool) if m.improved is None else m.improved


def session_orders(day: Day) -> pd.DataFrame:
    """Every order sent during the session, one row each.

    `idx` (its submission), side, price, size, `executed` shares, `last` (its last execution, -1 if none), `better`
    (some of it traded at a better price than it showed, see `markout.lob.itch`), `end` (the message that ended it),
    `life` in seconds, `place` (+1 if it improved the best quote of its side, 0 if it joined it, -1 if it went deeper),
    `whole` (never cancelled in part) and `closed` (its end is in the file)."""
    m, b = day.messages, day.book
    n, better = np.arange(len(m)), improved(m)
    is_ex, is_del, is_new = (m.type == k for k in (MsgType.EXECUTE, MsgType.DELETE, MsgType.SUBMIT))
    is_ex, is_del = is_ex | better, is_del & ~better
    ex = pd.DataFrame({"id": m.order_id[is_ex], "executed": m.size[is_ex], "last": n[is_ex], "better": better[is_ex]})
    ex = ex.groupby("id").agg(executed=("executed", "sum"), last=("last", "max"), better=("better", "any"))
    gone = pd.DataFrame({"id": m.order_id[is_del], "deleted": n[is_del]}).drop_duplicates("id").set_index("id")
    r = pd.DataFrame({"id": m.order_id[is_new], "idx": n[is_new]}).drop_duplicates("id").set_index("id")
    i = r["idx"].to_numpy()
    r = r[(i > 0) & (m.time[i] > SESSION[0]) & (m.time[i] < SESSION[1])].join(ex).join(gone)
    r["executed"] = r["executed"].fillna(0).astype(np.int64)
    r["last"] = r["last"].fillna(-1).astype(np.int64)
    r["better"] = r["better"].eq(True)
    i = r["idx"].to_numpy()
    r["side"], r["price"], r["size"] = m.direction[i], m.price[i], m.size[i]
    r["whole"] = ~r.index.isin(np.unique(m.order_id[(m.type == MsgType.CANCEL) & ~better]))
    r["closed"] = (r["executed"] == r["size"]) | r["deleted"].notna()
    r["end"] = r["deleted"].fillna(r["last"]).astype(np.int64)
    r["life"] = np.where(r["closed"], m.time[r["end"].to_numpy()] - m.time[i], np.nan)
    side = r["side"].to_numpy()
    best = np.where(side > 0, b.bid_price[i - 1, 0], b.ask_price[i - 1, 0])  # in the book this order joined
    r["place"] = np.sign(side * (r["price"].to_numpy() - best)).astype(np.int8)
    return r.drop(columns="deleted").reset_index(drop=True)


def joined_best(day: Day, max_life: float = MAX_LIFE) -> pd.DataFrame:
    """The orders whose fate the fill models are tested on: they joined the best quote on their side, and lived for up to
    `max_life` seconds. Left out: orders that improved the price (they start a new queue, so there is nothing to test) or
    went deeper, orders with a partial cancel (they do not keep one size), and orders still open at the end of the file."""
    r = session_orders(day)
    return r[(r["place"] == 0) & r["whole"] & r["closed"] & (r["life"] <= max_life)].reset_index(drop=True)


def coverage(r: pd.DataFrame, max_life: float = MAX_LIFE) -> dict:
    """[all, those that traded] for each kind of order: where it went, and why an order that joined is left out."""
    joined, known = r["place"] == 0, r["whole"] & r["closed"]
    parts = {
        "improved": r["place"] > 0,
        "deeper": r["place"] < 0,
        "partly cancelled": joined & ~r["whole"],
        "still open": joined & r["whole"] & ~r["closed"],
        "old": joined & known & (r["life"] > max_life),
        "tested": joined & known & (r["life"] <= max_life),
    }
    return {k: [int(z.sum()), int((z & (r["executed"] > 0)).sum())] for k, z in parts.items()}


def clones(day: Day, real: pd.DataFrame, in_feed: bool = True) -> Orders:
    """A copy of each real order, placed one message before it and pulled when it was.

    A trade can carry the same nanosecond as the pull. The copy must not see one that came after it,
    so it leaves half a nanosecond early, unless the real order itself traded in that nanosecond.

    `in_feed` tells the L2 models that the order behind the copy is the order itself. Its owner would
    know that: they know their own order is resting, so it was not the one that just left."""
    at, end, last = (real[c].to_numpy() for c in ("idx", "end", "last"))
    t = day.messages.time
    pulled = (real["executed"] < real["size"]).to_numpy()
    traded_then = (last >= 0) & (t[last] == t[end])
    wait = t[end] - t[at - 1] - np.where(pulled & ~traded_then, 0.5e-9, 0.0)
    side, price, size = (real[c].to_numpy() for c in ("side", "price", "size"))
    return Orders.make(at - 1, side, price, size, wait, in_feed)


def draw_sample(real: pd.DataFrame, k: int = SAMPLE, seed: int = 0) -> pd.DataFrame:
    """Up to k orders that traded and k that did not, each with the weight that restores the full mix."""
    parts = []
    for part in (real[real["executed"] > 0], real[real["executed"] == 0]):
        s = part.sample(min(k, len(part)), random_state=seed).sort_index()
        parts.append(s.assign(weight=len(part) / max(len(s), 1)))
    return pd.concat(parts, ignore_index=True)


def reproduced(day: Day, real: pd.DataFrame, f: Fills) -> np.ndarray:
    """The orders that traded and whose copy was filled for the same shares at the same moment."""
    traded, when = (real["executed"] > 0).to_numpy(), np.full(len(real), np.nan)
    when[traded] = day.messages.time[real["last"].to_numpy()[traded]]
    same_shares = f.filled_qty == real["executed"].to_numpy()
    return traded & same_shares & (np.nan_to_num(f.fill_time, nan=-1.0) == when)


def score(day: Day, real: pd.DataFrame, f: Fills) -> dict:
    """What the fills `f` say happened to the copies, next to what happened. Weighted counts of orders."""
    w, traded, says = real["weight"].to_numpy(), (real["executed"] > 0).to_numpy(), f.filled_qty > 0
    counts = (traded, ~traded, says, reproduced(day, real, f), traded & ~says, ~traded & says)
    return {k: float(w[z].sum()) for k, z in zip(COUNTS, counts)}


def missed_because(day: Day, real: pd.DataFrame, f: Fills) -> dict:
    """Why the queue model does not reproduce a real fill. Some of the order traded at a better price than it showed
    (`better`), or its price left the visible levels, where the model stops following it (`out_of_view`)."""
    w, traded, better = real["weight"].to_numpy(), (real["executed"] > 0).to_numpy(), real["better"].to_numpy()
    lost, hidden = traded & ~reproduced(day, real, f), f.end_reason == End.LEVEL_EXIT
    parts = {"better": lost & better, "out_of_view": lost & ~better & hidden, "other": lost & ~better & ~hidden}
    return {**{k: float(w[z].sum()) for k, z in parts.items()}, "traded_better": float(w[traded & better].sum())}


def own_price(day: Day, orders: Orders, f: Fills) -> float:
    """The part of the filled shares that executions at the order's own price brought. The rest went past the order."""
    m, k = day.messages, f.part_order
    at = (m.type[f.part_idx] == MsgType.EXECUTE) & (m.price[f.part_idx] == orders.price[k])
    return float(f.part_qty[at].sum() / f.part_qty.sum()) if len(k) else float("nan")


def rates(s: dict) -> dict:
    """Shares from summed counts. Of the orders that traded: filled for the right shares at the right
    time (`exact`), or not at all (`missed`). Of the fills reported: those that never happened
    (`phantom`). Fills reported per real one (`fill_ratio`). Of all orders: those whose outcome,
    filled or not, is wrong (`wrong`)."""
    return {
        "exact": s["exact"] / s["traded"],
        "missed": s["missed"] / s["traded"],
        "phantom": s["false"] / s["says_filled"],
        "fill_ratio": s["says_filled"] / s["traded"],
        "wrong": (s["missed"] + s["false"]) / (s["traded"] + s["untraded"]),
    }


def cancel_ages(day: Day, real: pd.DataFrame) -> dict:
    """How often orders of a given age are pulled: deletions per AGES bin, and the seconds that orders
    spent at that age. Their ratio is the cancel rate per second."""
    life = real["life"].to_numpy()
    pulled = real["executed"].to_numpy() < real["size"].to_numpy()
    events = np.histogram(life[pulled], AGES)[0]
    seconds = [np.clip(life - lo, 0.0, hi - lo).sum() for lo, hi in zip(AGES[:-1], AGES[1:])]
    return {"pulled": events.tolist(), "seconds": [float(x) for x in seconds]}


# ------------------------------------------------------------------------------- the queues themselves
def queue_order(day: Day, every: int = POSITION_EVERY, until: float = SESSION[1]) -> dict:
    """Walk every price level's queue, order by order, and measure two things from 09:35 to `until`.

    * Visible executions that did not go to the first order in line: an order that joined earlier was
      still resting at that price. If everyone in front is gone within the same timestamp, one
      aggressive order took the level and its prints came out of order (`sweep`); otherwise the
      order had a priority the feed does not show (`jump`).
    * For one cancel in `every`, the share of the rest of the queue that stood in front of the
      cancelled order: its distribution over GRID and its sum, weighted by the shares cancelled.

    Shares that traded at a better price than displayed (`improved`) are neither: they leave the queue uncounted.

    The file is blind outside the visible levels, so a queue is forgotten when its price leaves them:
    its orders can be cancelled unseen. Orders whose place is not known (`unknown`: forgotten ones, or
    sent before the open or out of sight) are taken to stand in front of the others, and an execution
    of one counts as in turn, so the two counts above are lower bounds. The position curve is also
    kept for the queues that hold no unknown share (`known_only`)."""
    m, b = day.messages, day.book
    level: dict[tuple[int, int], dict[int, int]] = defaultdict(dict)  # (side, price) -> {id: shares}, oldest first
    known: dict[tuple[int, int], int] = defaultdict(int)
    where: dict[int, tuple[int, int]] = {}
    sides = {1: (b.bid_price, b.bid_size), -1: (b.ask_price, b.ask_size)}
    count, better = dict.fromkeys(("executions", "unknown", "sweep", "jump", "improved"), 0), improved(m)
    pending: list[tuple[tuple[int, int], list[int]]] = []  # out-of-turn executions of the current timestamp
    t_pending, cancels, dropped = -1.0, 0, -1
    # messages after which the last visible price moved towards the market, so that levels dropped out of view
    last = {1: b.bid_price[:, -1], -1: b.ask_price[:, -1]}
    drops = np.zeros(len(m) + 1, bool)
    drops[1 : len(m)] = (np.diff(last[1]) > 0) | (np.diff(last[-1]) < 0)
    curve = {"all": np.zeros(len(GRID)), "known_only": np.zeros(len(GRID))}
    weight = {"all": 0.0, "known_only": 0.0}
    in_front = {"all": 0.0, "known_only": 0.0}

    def settle() -> None:
        for key, ahead in pending:
            q = level[key]
            count["jump" if any(o in q for o in ahead) else "sweep"] += 1
        pending.clear()

    def shown(i: int, key: tuple[int, int]) -> int:
        """Displayed shares at the price just before message i (0 if it is out of view)."""
        px, sz = sides[key[0]]
        k = np.flatnonzero(px[i - 1] == key[1])
        return int(sz[i - 1][k[0]]) if k.size else 0

    def forget(i: int) -> None:
        """Drop the queues that were visible before message i and are beyond the last level after it."""
        for side, (px, _) in sides.items():
            for price in px[i - 1][::-1].tolist():
                if side * price >= side * int(last[side][i]):
                    break
                for o in level.pop((side, price), ()):
                    del where[o]
                known.pop((side, price), None)

    chunk = 250_000
    for lo in range(0, len(m), chunk):
        arrays = (drops, m.time, m.type, m.order_id, m.size, m.price, m.direction, better)
        cols = (a[lo : lo + chunk].tolist() for a in arrays)
        for i, (drop, t, ty, oid, size, price, side, traded) in enumerate(zip(*cols), start=lo):
            if dropped >= 0:
                if pending:
                    settle()
                forget(dropped)
                dropped = -1
            if t >= until:
                settle()
                break
            if drop:
                dropped = i  # after this message is applied
            if pending and t != t_pending:
                settle()
            if ty == MsgType.SUBMIT:
                key = (side, price)
                level[key][oid] = size
                known[key] += size
                where[oid] = key
                continue
            if ty not in (MsgType.CANCEL, MsgType.DELETE, MsgType.EXECUTE):
                continue
            inside = i > 0 and SESSION[0] < t < until
            if inside and ty == MsgType.EXECUTE:
                count["executions"] += 1
            count["improved"] += inside and traded
            if oid not in where:
                if inside and ty == MsgType.EXECUTE:
                    count["unknown"] += 1
                continue
            key = where[oid]
            q = level[key]
            if inside and ty == MsgType.EXECUTE:
                if next(iter(q)) != oid:
                    ahead = []
                    for o in q:
                        if o == oid:
                            break
                        ahead.append(o)
                    pending.append((key, ahead))
                    t_pending = t
            elif inside and not traded:
                cancels += 1
                total = shown(i, key) if cancels % every == 0 else 0
                rest, hidden = total - q[oid], total - known[key]
                if rest > 0 and hidden >= 0:
                    front = hidden
                    for o, x in q.items():
                        if o == oid:
                            break
                        front += x
                    hit = size * (front / rest <= GRID + 1e-12)
                    for k in ("all", "known_only") if hidden == 0 else ("all",):
                        curve[k] += hit
                        weight[k] += size
                        in_front[k] += size * front / rest
            left = q[oid] - size
            if ty == MsgType.DELETE or left <= 0:
                known[key] -= q[oid]
                del q[oid], where[oid]
            else:
                known[key] -= size
                q[oid] = left
        else:
            continue
        break
    settle()
    return {
        **count,
        "cancel_weight": weight,
        "cancel_in_front": in_front,
        "cancel_at_most": {k: v.tolist() for k, v in curve.items()},
    }


def raw_out_of_turn(day: str, ticker: str, until: float = RAW_UNTIL) -> dict:
    """The counts of `queue_order` again, 09:35 to `until`, from the exchange's own file: every order since
    the first of the day is known, at every price. Message C at a price other than the displayed one is not
    a trade in that queue (`improved`). Order numbers rise during the day, so an order that overtakes one with a
    higher number had reached the exchange first and was only shown later (`entered_first`)."""
    path = next(f for f in sorted(itch.ITCH_RAW.glob("*.gz")) if str(itch.file_date(f)) == day)
    ours, name = -1, ticker.encode().ljust(8)
    orders: dict[int, list] = {}  # id -> [level, shares]
    level: dict[tuple[bytes, int], dict[int, None]] = defaultdict(dict)  # (side, price) -> ids, oldest first
    count = dict.fromkeys(("executions", "out_of_turn", "entered_first", "improved"), 0)

    def add(ref: int, key: tuple[bytes, int], shares: int) -> None:
        orders[ref] = [key, shares]
        level[key][ref] = None

    def take(ref: int, shares: int | None) -> None:
        o = orders[ref]
        o[1] -= o[1] if shares is None else shares
        if o[1] <= 0:
            del level[o[0]][ref], orders[ref]

    tail = b""
    for chunk in itch.feed(path):
        buf, pos = tail + chunk, 0
        while pos + 2 <= len(buf):
            end = pos + 2 + ((buf[pos] << 8) | buf[pos + 1])
            if end > len(buf):
                break
            at, kind = pos + 2, buf[pos + 2 : pos + 3]
            pos = end
            if kind == b"R":
                r = itch.DIRECTORY.unpack_from(buf, at)
                ours = r[1] if r[5] == name else ours
                continue
            if (buf[at + 1] << 8 | buf[at + 2]) != ours:
                continue
            _, _, _, hi, lo = struct.unpack_from(itch.HEAD, buf, at)
            t = ((hi << 32) | lo) / 1e9
            if t >= until:
                return count
            if kind in b"AF":
                ref, side, shares, _, price = itch.ADD.unpack_from(buf, at)[5:10]
                add(ref, (side, price), shares)
            elif kind in b"EC":
                ref, shares = (itch.EXEC if kind == b"E" else itch.EXEC_PX).unpack_from(buf, at)[5:7]
                if t > SESSION[0]:
                    key = orders[ref][0]
                    if kind == b"C" and itch.EXEC_PX.unpack_from(buf, at)[9] != key[1]:
                        count["improved"] += 1
                    else:
                        count["executions"] += 1
                        first = next(iter(level[key]))
                        count["out_of_turn"] += first != ref
                        count["entered_first"] += ref < first
                take(ref, shares)
            elif kind == b"X":
                take(*itch.CANCEL.unpack_from(buf, at)[5:7])
            elif kind == b"D":
                take(itch.DELETE.unpack_from(buf, at)[5], None)
            elif kind == b"U":
                old, new, shares, price = itch.REPLACE.unpack_from(buf, at)[5:9]
                side = orders[old][0][0]
                take(old, None)
                add(new, (side, price), shares)
        tail = buf[pos:]
    return count


def check_raw(job: tuple[str, str]) -> dict:
    """One stock-day's counts from the raw feed next to those of the walk, over the same hours."""
    day, ticker = job
    walk = queue_order(lobster.load_day(ticker, day), every=10**9, until=RAW_UNTIL)
    return {
        "day": day,
        "ticker": ticker,
        "raw": raw_out_of_turn(day, ticker),
        "walk": {
            "executions": walk["executions"],
            "out_of_turn": walk["sweep"] + walk["jump"],
            "improved": walk["improved"],
        },
    }


# -------------------------------------------------------------------------------------- one stock-day
def cell(day: str, ticker: str, engine: str = "auto") -> dict:
    """Every model on one stock-day: the copies of its real orders, then the hypothetical orders of
    reports 07 and 08 with the order-level queue as the truth."""
    t0 = time.perf_counter()
    d = lobster.load_day(ticker, day)
    m, b = d.messages, d.book
    everyone, lived = session_orders(d), joined_best(d, math.inf)
    real, old = (lived[z].reset_index(drop=True) for z in (lived["life"] <= MAX_LIFE, lived["life"] > MAX_LIFE))
    s, long = draw_sample(real), draw_sample(old, OLD_SAMPLE)
    copies, blind = clones(d, s), clones(d, s, in_feed=False)
    grid = sample_orders(d).orders
    guess = {t: match_cancels(m, b, t, engine=engine) for t in TAUS}
    truth = true_cancels(m)
    named = {"ids": truth, "sizes": match_sizes(m), "all sizes": match_sizes(m, last=None)}

    def run(orders: Orders, model: str) -> Fills:
        kind, power, source, split = MODELS[model]
        cancels = None if source is None else named[source] if isinstance(source, str) else guess[source]
        return simulate(m, b, orders, kind, engine, power, cancels, split)

    def markout(f: Fills) -> float:
        z = f.filled_qty > 0
        if not z.any():
            return float("nan")
        gain = after_fill(d, grid, f, H)[z] / grid.price[z] * 1e4
        return float(np.average(gain, weights=f.filled_qty[z]))

    in_line, queue = simulate(m, b, copies, "fifo", engine), simulate(m, b, grid, "fifo", engine)
    fills, against = queue.filled_qty > 0, {}
    for k in L2:
        f = run(grid, k)
        z = f.filled_qty > 0
        against[k] = {
            "bias_pp": 100 * float(z.mean() - fills.mean()),
            "wrong": float((z != fills).mean()),
            "dmk_bps": markout(f) - markout(queue),
        }
    again = simulate(m, b, grid, "l2", engine, cancels=match_cancels(m, b, TAU, seed=1, engine=engine))
    pulled = (truth[:, 0] > -2) & ~improved(m) & (m.time > SESSION[0]) & (m.time < SESSION[1])
    return {
        "day": day,
        "ticker": ticker,
        "tick_class": compute_facts(d).tick_class,
        "joined": int(len(real)),
        "traded": int((real["executed"] > 0).sum()),
        "tested": int(len(s)),
        "median_life_s": float(real["life"].median()),
        "coverage": coverage(everyone),
        "models": {k: score(d, s, run(copies, k)) for k in MODELS},
        "missed_because": missed_because(d, s, in_line),
        "own_price": {"copies": own_price(d, copies, in_line), "grid": own_price(d, grid, queue)},
        "blind": {k: score(d, s, run(blind, k)) for k in ("n=1", MATCHED)},
        "old": {k: score(d, long, run(clones(d, long), k)) for k in OLD_KEYS},
        "grid_orders": len(grid),
        "grid": against,
        "seed_flips": float(((run(grid, MATCHED).filled_qty > 0) != (again.filled_qty > 0)).mean()),
        "cancels": {
            "n": int(pulled.sum()),
            "whole": int((pulled & (m.type == MsgType.DELETE)).sum()),
            "right_order": int((pulled & (guess[TAU][:, 0] == truth[:, 0])).sum()),
        },
        "ages": cancel_ages(d, lived),
        "queue": queue_order(d),
        "seconds": time.perf_counter() - t0,
    }


def collect(days: list[str], tickers: tuple[str, ...] = TICKERS, jobs: int = 2) -> list[dict]:
    """Every stock-day, `jobs` at a time (each holds one day of one stock in memory)."""
    todo = [(d, t) for d in days for t in tickers if lobster.available((t,), d)]
    out = []
    with ProcessPoolExecutor(jobs) as pool:
        for c in pool.map(cell, *zip(*todo)):
            out.append(c)
            q = c["queue"]
            print(
                f"  {c['day']} {c['ticker']:5s} {c['tested']:>6,} of {c['joined']:>9,} orders  exact: fifo "
                f"{100 * rates(c['models']['fifo'])['exact']:.1f}%  size and age {100 * rates(c['models'][MATCHED])['exact']:.1f}%  "
                f"pro rata {100 * rates(c['models']['n=1'])['exact']:.1f}%  out of turn "
                f"{100 * (q['sweep'] + q['jump']) / max(q['executions'], 1):.1f}%  ({c['seconds']:.0f}s)",
                flush=True,
            )
    return out


# ------------------------------------------------------------------------------------- summary
class Pool:
    """Counts summed over stocks and days, and 95% intervals in which a day is one observation. Two models are compared
    on the same days, so their difference is paired."""

    def __init__(self, cells: list[dict]):
        self.cells, self.days = cells, sorted({c["day"] for c in cells})

    def _over(self, get: Callable[[dict], dict], measure: str) -> Callable[[np.ndarray], float]:
        """The rate over any set of days."""
        per_day = np.array([[sum(get(c)[k] for c in self.cells if c["day"] == d) for k in COUNTS] for d in self.days])
        return lambda days: float(rates(dict(zip(COUNTS, per_day[days].sum(0))))[measure])

    def rate(self, get: Callable[[dict], dict], measure: str) -> dict:
        return jackknife_ci(self._over(get, measure), len(self.days))

    def difference(self, a: Callable[[dict], dict], b: Callable[[dict], dict], measure: str) -> dict:
        one, other = self._over(a, measure), self._over(b, measure)
        return jackknife_ci(lambda days: one(days) - other(days), len(self.days))

    def average(self, get: Callable[[dict], float]) -> dict:
        """Mean over stock-days."""
        return mean_ci([float(np.mean([get(c) for c in self.cells if c["day"] == d])) for d in self.days])


def by_model(k: str, part: str = "models") -> Callable[[dict], dict]:
    return lambda c: c[part][k]


def on_grid(k: str, measure: str, f: Callable[[float], float] = float) -> Callable[[dict], float]:
    return lambda c: f(c["grid"][k][measure])


def chosen(cells: list[dict], keys: tuple[str, ...], wrong: Callable[[list[dict], str], float]) -> dict:
    """The setting with the fewest wrong outcomes on all other days, for each day in turn."""
    out = {}
    for d in sorted({c["day"] for c in cells}):
        rest = [c for c in cells if c["day"] != d]
        out[d] = min(keys, key=lambda k: wrong(rest, k))
    return out


def summarize(cells: list[dict], raw: list[dict]) -> dict:
    pool = Pool(cells)
    measures = ("exact", "missed", "phantom", "fill_ratio", "wrong")

    def total(cs: list[dict], k: str) -> dict:
        return rates({f: sum(c["models"][k][f] for c in cs) for f in COUNTS})

    tickers = [t for t in TICKERS if any(c["ticker"] == t for c in cells)]
    of = {t: [c for c in cells if c["ticker"] == t] for t in tickers}
    wrong: dict[str, Callable[[list[dict], str], float]] = {
        "real": lambda cs, k: total(cs, k)["wrong"],
        "grid": lambda cs, k: float(np.mean([c["grid"][k]["wrong"] for c in cs])),
    }
    # the power, one for all stocks; and the two constants of the size match, for each stock by itself
    picks = {part: chosen(cells, POWER_KEYS, f) for part, f in wrong.items()}
    splits = {part: {t: chosen(cs, SIZE_KEYS, f) for t, cs in of.items()} for part, f in wrong.items()}

    def picked(c: dict) -> dict:
        return c["models"][picks["real"][c["day"]]]

    def tuned(c: dict) -> dict:
        return c["models"][splits["real"][c["ticker"]][c["day"]]]

    def tuned_grid(c: dict) -> dict:
        return c["grid"][splits["grid"][c["ticker"]][c["day"]]]

    def with_old(k: str) -> Callable[[dict], dict]:
        return lambda c: {f: c["models"][k][f] + c["old"][k][f] for f in COUNTS}

    curve = {  # every stock-day counts the same, whatever its size
        k: np.mean([np.array(c["queue"]["cancel_at_most"][k]) / c["queue"]["cancel_weight"][k] for c in cells], 0)
        for k in ("all", "known_only")
    }

    def in_front(cs: list[dict]) -> float:
        return float(np.mean([c["queue"]["cancel_in_front"]["all"] / c["queue"]["cancel_weight"]["all"] for c in cs]))

    traded, untraded = (sum(c["models"]["fifo"][k] for c in cells) for k in ("traded", "untraded"))
    ages = {k: np.sum([c["ages"][k] for c in cells], 0) for k in ("pulled", "seconds")}
    q = {k: sum(c["queue"][k] for c in cells) for k in ("executions", "unknown", "sweep", "jump", "improved")}
    cancels = {k: sum(c["cancels"][k] for c in cells) for k in ("n", "whole", "right_order")}
    return {
        "meta": {
            "days": pool.days,
            "tickers": tickers,
            "stock_days": len(cells),
            "joined": sum(c["joined"] for c in cells),
            "traded": sum(c["traded"] for c in cells),
            "tested": sum(c["tested"] for c in cells),
            "median_life_s": float(np.median([c["median_life_s"] for c in cells])),
            "grid_orders": sum(c["grid_orders"] for c in cells),
            "max_life_s": MAX_LIFE,
            "tau_s": TAU,
        },
        "coverage": {k: [sum(c["coverage"][k][i] for c in cells) for i in (0, 1)] for k in cells[0]["coverage"]},
        "missed_because": {k: sum(c["missed_because"][k] for c in cells) for k in cells[0]["missed_because"]}
        | {"traded": traded},
        "never_fills": traded / (traded + untraded),  # the share of wrong outcomes of a model that never fills
        "own_price": {k: float(np.nanmean([c["own_price"][k] for c in cells])) for k in ("copies", "grid")}
        | {"by_ticker": {t: float(np.nanmean([c["own_price"]["grid"] for c in cs])) for t, cs in of.items()}},
        "real": {k: {x: pool.rate(by_model(k), x) for x in measures} for k in MODELS},
        "with_old": {k: {x: pool.rate(with_old(k), x) for x in measures} for k in OLD_KEYS},
        "blind": {k: {x: pool.rate(by_model(k, "blind"), x) for x in measures} for k in ("n=1", MATCHED)},
        "by_ticker": {
            t: {
                "tick_class": max(cls := [c["tick_class"] for c in cs], key=cls.count),
                "joined": sum(c["joined"] for c in cs),
                "out_of_turn": sum(c["queue"]["sweep"] + c["queue"]["jump"] for c in cs)
                / sum(c["queue"]["executions"] for c in cs),
                "in_front": in_front(cs),
                **{k: total(cs, k) for k in MODELS},
                "old": {
                    k: rates({f: sum(c["models"][k][f] + c["old"][k][f] for c in cs) for f in COUNTS}) for k in OLD_KEYS
                },
            }
            for t, cs in of.items()
        },
        "grid": {
            k: {
                "bias_pp": pool.average(on_grid(k, "bias_pp")),
                "wrong": pool.average(on_grid(k, "wrong")),
                "abs_dmk_bps": pool.average(on_grid(k, "dmk_bps", abs)),
            }
            for k in L2
        },
        "best_power": {
            "picks": picks,
            "real": {x: pool.rate(picked, x) for x in measures},
            "grid": {
                "wrong": pool.average(lambda c: c["grid"][picks["grid"][c["day"]]]["wrong"]),
                "abs_dmk_bps": pool.average(lambda c: abs(c["grid"][picks["grid"][c["day"]]]["dmk_bps"])),
            },
        },
        "tuned_sizes": {
            "picks": splits,
            "real": {x: pool.rate(tuned, x) for x in measures},
            "grid": {
                "bias_pp": pool.average(lambda c: tuned_grid(c)["bias_pp"]),
                "wrong": pool.average(lambda c: tuned_grid(c)["wrong"]),
                "abs_dmk_bps": pool.average(lambda c: abs(tuned_grid(c)["dmk_bps"])),
            },
        },
        "gain_over_memory": {  # the size and age rule minus the size match that remembers everything: what age adds
            "exact": pool.difference(by_model(MATCHED), by_model(ALL_SIZES), "exact"),
            "wrong": pool.difference(by_model(MATCHED), by_model(ALL_SIZES), "wrong"),
            "grid_wrong": pool.average(lambda c: c["grid"][MATCHED]["wrong"] - c["grid"][ALL_SIZES]["wrong"]),
        },
        "gain": {  # the size and age rule minus the best power, paired by day
            "exact": pool.difference(by_model(MATCHED), picked, "exact"),
            "wrong": pool.difference(by_model(MATCHED), picked, "wrong"),
            "grid_wrong": pool.average(
                lambda c: c["grid"][MATCHED]["wrong"] - c["grid"][picks["grid"][c["day"]]]["wrong"]
            ),
            "grid_abs_dmk_bps": pool.average(
                lambda c: abs(c["grid"][MATCHED]["dmk_bps"]) - abs(c["grid"][picks["grid"][c["day"]]]["dmk_bps"])
            ),
        },
        "seed_flips": pool.average(lambda c: c["seed_flips"]),
        "cancels": {**cancels, "position": {"at": GRID, **curve, "mean": in_front(cells)}},
        "ages": {"edges_s": AGES, **ages, "per_second": ages["pulled"] / ages["seconds"]},
        "queue": q,
        "raw": raw,
        "cells": cells,
    }


# ------------------------------------------------------------------------------------- figures
LABEL = {
    "touch": "Touch",
    "through": "Trade-through",
    "fifo": "FIFO queue (order ids)",
    "known": "L2, every cancel known",
    MATCHED: "L2, size and age",
    PUBLISHED: "L2, size match",
    PLAIN: "L2, size match, 0 and 1",
    "n=1": "L2, pro rata",
    "n=2": "L2, power 2",
    "n=3": "L2, power 3",
}


def setting(k: str) -> str:
    """How a setting of the L2 model is called in the tables and figures."""
    named = {
        PUBLISHED: "size match, as published",
        PLAIN: "size match, 0 and 1",
        ALL_SIZES: "size match, 0 and 1, no limit",
        "known": "every cancel known",
    }
    if k in named:
        return named[k]
    kind, value = k.split("=")
    if kind == "tau":
        return f"size and age, τ = {'1 ns' if float(value) == 1e-9 else value + ' s'}"
    return {"1": "pro rata (n = 1)", "inf": "all behind (n = ∞)"}.get(value, f"power n = {value}")


def draw_models(res: dict) -> Callable:
    order = ("through", "touch", "n=1", "n=3", PUBLISHED, MATCHED, "known", "fifo")

    def draw():
        fig, ax = mp.subplots(w=7.2, h=3.6)
        y = np.arange(len(order))
        for i, k in enumerate(order):
            each = [100 * v[k]["exact"] for v in res["by_ticker"].values()]
            ax.plot(each, [i] * len(each), "o", ms=4, color=mp.ink("muted"), alpha=0.55, mew=0, label="one stock")
            r = res["real"][k]["exact"]
            ax.plot(100 * r["mean"], i, "o", ms=9, color=mp.series(0), mec=mp.surface(), mew=1.5, label="all stocks")
        ax.set_yticks(y, [LABEL[k] for k in order], fontsize=9)
        ax.set_xlim(0, 101)
        ax.grid(True, axis="x")
        ax.grid(False, axis="y")
        ax.set_xlabel("real fills reproduced: same shares, same moment (%)")
        handles, names = ax.get_legend_handles_labels()
        mp.legend(ax, handles=handles[:2][::-1], labels=names[:2][::-1], loc="upper left", fontsize=8.5)
        mp.title(
            ax, "Who gets a real order's fill right?", "A copy placed right in front of each real order that traded"
        )
        return fig

    return draw


def draw_cancels(res: dict) -> Callable:
    edges, rate = np.array(res["ages"]["edges_s"]), np.array(res["ages"]["per_second"])
    mid = np.sqrt(edges[1:] * edges[:-1])
    at, seen = np.array(res["cancels"]["position"]["at"]), np.array(res["cancels"]["position"]["all"])

    def draw():
        fig, (a, b) = mp.subplots(1, 2, w=7.2, h=3.6)
        a.plot(mid, rate, lw=2, color=mp.series(0))
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xlabel("age of the order (s)")
        a.set_ylabel("chance of being pulled, per second", fontsize=9)
        mp.title(a, "Young orders are the ones that leave", "Orders that joined the best quote")
        b.plot(100 * at, 100 * seen, lw=2, color=mp.series(0), label="measured")
        for k, n in enumerate((1, 2, 3), start=1):
            b.plot(100 * at, 100 * at**n, lw=1.5, color=mp.series(k), label="pro rata" if n == 1 else f"power {n}")
        b.set_xlabel("place in the queue (0 = first, 100 = last)")
        b.set_ylabel("cancelled shares from there or ahead (%)", fontsize=9)
        mp.legend(b, loc="upper left", fontsize=8.5)
        mp.title(b, "Most cancels come from the back", "No power has the right shape")
        return fig

    return draw


def draw_settings(res: dict) -> Callable:
    def draw():
        fig, axes = mp.subplots(1, 2, w=7.2, h=4.0)
        for ax, part, title, truth in (
            (axes[0], "real", "Wrong on real orders", "against what happened"),
            (axes[1], "grid", "Wrong on hypothetical ones", "against the order-level queue"),
        ):
            for i, k in enumerate(SHOWN):
                c = res[part][k]["wrong"]
                color = mp.series(("n", "tau", "known", "size").index(k.split("=")[0]))
                ax.plot([100 * c["lo"], 100 * c["hi"]], [i, i], lw=1.5, color=color)
                ax.plot(100 * c["mean"], i, "o", ms=7, color=color, mec=mp.surface(), mew=1.5)
            ax.set_yticks(range(len(SHOWN)), [setting(k) if ax is axes[0] else "" for k in SHOWN], fontsize=8.5)
            ax.invert_yaxis()
            ax.set_xlim(left=0)
            ax.grid(True, axis="x")
            ax.grid(False, axis="y")
            ax.set_xlabel("filled or not: wrong outcomes (%)", fontsize=9)
            mp.title(ax, title, truth)
        return fig

    return draw


def figures(res: dict) -> None:
    mp.render("j_real_orders", draw_models(res))
    mp.render("j_cancels", draw_cancels(res))
    mp.render("j_l2_settings", draw_settings(res))


# ------------------------------------------------------------------------------------- report
def pct(c: dict | float, digits: int = 1, interval: bool = False) -> str:
    if not isinstance(c, dict):
        return f"{100 * c:.{digits}f}%"
    text = f"{100 * c['mean']:.{digits}f}%"
    return f"{text} [{100 * c['lo']:.{digits}f}, {100 * c['hi']:.{digits}f}]" if interval else text


def _raw_text(raw: list[dict]) -> str:
    """The queue walk repeated on the exchange's own file, for the stock-days that were checked."""
    if not raw:
        return ""

    def each(part: str, k: str) -> str:
        return R.join([f"{r[part][k]:,}" for r in raw])

    where = R.join([f"{r['ticker']} on {r['day']}" for r in raw])
    same = all(r["raw"]["executions"] == r["walk"]["executions"] for r in raw)
    earlier = all(r["raw"]["entered_first"] == r["raw"]["out_of_turn"] for r in raw)
    return (
        " As a check on the converted files, which stop at ten price levels, I walked the exchange's own file order by "
        f"order from the first message of the day to 11:00 for {where}. "
        + (
            f"Both show the same {each('raw', 'executions')} executions at the displayed price after 09:35. "
            if same
            else f"It has {each('raw', 'executions')} executions at the displayed price after 09:35, the converted files "
            f"{each('walk', 'executions')}. "
        )
        + f"In the exchange's file {each('raw', 'out_of_turn')} of them went out of turn"
        + (
            ", every time to an order with a lower number than the one it overtook: it had reached the exchange earlier and "
            "was only shown later, when the market opened"
            if earlier
            else ""
        )
        + f". The converted files count {each('walk', 'out_of_turn') if any(r['walk']['out_of_turn'] for r in raw) else 'none'}, "
        "because they do not know the place of orders from before the open."
    )


def _example() -> str:
    """The size and age rule against pro rata on three orders."""
    ages, ahead, behind = (5.0, 0.3), 400, 100
    w = [1 / (TAU + a) for a in ages]
    return (
        "For example, orders of 100, 300 and 100 shares stand at our price, 5 s, 2 s and 0.3 s old, and ours joined "
        "after the first two. If 300 shares leave, only one order fits, and it was in front of us. If 100 leave, two "
        f"fit; the young one, behind us, gets {pct(w[1] / sum(w), 0)} of the probability. Pro rata would say that "
        f"{100 * ahead / (ahead + behind):.0f} of those 100 shares left from in front of us."
    )


def write(res: dict) -> str:
    meta, real, grid, best, gain = res["meta"], res["real"], res["grid"], res["best_power"], res["gain"]
    sizes, aged = res["tuned_sizes"], res["gain_over_memory"]
    days, q, cancels, ages = meta["days"], res["queue"], res["cancels"], res["ages"]
    stocks, why, cover, old = res["by_ticker"], res["missed_because"], res["coverage"], res["with_old"]
    late = q["sweep"] + q["jump"]
    seen = np.array(cancels["position"]["all"])
    depth = cancels["position"]["mean"]
    rate = dict(zip([round(float(e), 3) for e in ages["edges_s"]], ages["per_second"]))
    exact_by_tau = [real[f"tau={t:g}"]["exact"]["mean"] for t in TAUS]
    picks = {k: sorted(set(v.values())) for k, v in best["picks"].items()}
    all_traded = sum(traded for _, traded in cover.values())
    lost = why["better"] + why["out_of_view"] + why["other"]
    front = {t: v["in_front"] for t, v in stocks.items()}
    low, high = min(front, key=front.__getitem__), max(front, key=front.__getitem__)
    slowest = min(stocks, key=lambda t: stocks[t]["old"][MATCHED]["exact"])
    beaten = [t for t, v in stocks.items() if v[PLAIN]["exact"] > v[MATCHED]["exact"] + 0.002]  # more than a tie
    jumped = sorted((t for t in stocks if stocks[t]["out_of_turn"] > 0), key=lambda t: -stocks[t]["out_of_turn"])
    own, by_stock = res["own_price"], res["own_price"]["by_ticker"]
    kept, passed = max(by_stock, key=by_stock.__getitem__), min(by_stock, key=by_stock.__getitem__)

    def picked(k: str) -> str:
        return R.join([setting(p).replace("power ", "") for p in picks[k]])

    def share(k: str) -> str:
        """Of all orders that traded, those of one kind."""
        return pct(cover[k][1] / all_traded, 0)

    def points(c: dict, digits: int = 1) -> str:
        return f"{100 * c['mean']:+.{digits}f} [{100 * c['lo']:+.{digits}f}, {100 * c['hi']:+.{digits}f}]"

    lines = [
        "# 09 · Checked against real orders",
        "",
        (
            f"*Generated by `python -m markout.lob.real_orders` from {len(days)} NASDAQ ITCH sample days "
            f"({days[0]} to {days[-1]}) and {len(meta['tickers'])} stocks, the data of reports 07 and 08.*"
        ),
        "",
        (
            f"**Answer.** The simulated queue passes a test on {meta['tested'] / 1e6:.1f} million real orders. For "
            f"{pct(real['fifo']['exact'], interval=True)} of those that traded, a copy placed right in front of them "
            "fills for the same shares at the same moment"
            + (
                ", and every fill it reports did happen"
                if real["fifo"]["phantom"]["mean"] == 0
                else f", and {pct(real['fifo']['phantom'], 2)} of the fills it reports never happened"
            )
            + ". Most of the rest traded at a better price than they showed. A touch-fill backtest gets "
            f"{pct(real['touch']['exact'])} right, and {pct(real['touch']['phantom'], 0)} of the fills it reports never "
            "happened. With aggregated depth only (L2), the usual pro-rata rule reaches "
            f"{pct(real['n=1']['exact'])}. Matching each cancel to an earlier addition of the same size, as Firoozye "
            f"and Treleaven (2026) propose, reaches {pct(real[PUBLISHED]['exact'])}. Keeping the whole queue in mind and "
            f"weighing the age of the orders brings that to {pct(real[MATCHED]['exact'], interval=True)}, without reading "
            "an order id."
        ),
        "",
        "## The test",
        "",
        "Reports 02, 07 and 08 ask what would have happened to orders that nobody sent. Their yardstick is the most "
        "careful simulator, so they cannot say whether that simulator is right. NASDAQ's feed allows a harder test. "
        "Every displayed order has an id, so its fate is on record: when it joined, what it traded, when it was "
        "pulled.",
        "",
        "For each real order that joined the best quote, I put a hypothetical copy right in front of it: same side, "
        "price and size, placed one message earlier, and pulled when the real one was pulled. The copy has the real "
        "order's place in the queue and takes nothing from anyone.",
        "",
        "In a strict price-time queue the two must share one fate. So for the queue model this is a test of the data and "
        "the code, and the thing to look at is what is missing from 100%. It says nothing about market impact, or about "
        "an order that stays when the market moves past it (see the limitations). For touch fills and the L2 rules, "
        "which do not know the queue, it measures how good the guess is.",
        "",
        (
            f"On these {meta['stock_days']} stock-days {meta['joined']:,} orders joined the best quote, kept their size and "
            f"were gone within {meta['max_life_s']:.0f} s. {meta['traded']:,} of them traded, at least in part. On a typical "
            f"stock-day half of them had left after {1e3 * meta['median_life_s']:.0f} ms. I test up to {SAMPLE:,} that "
            f"traded and {SAMPLE:,} that did not per stock-day, {meta['tested']:,} in all, weighted back to the full mix."
        ),
        "",
        (
            f"Of all orders that traded, {share('tested')} are of this kind. The others improved the price "
            f"({share('improved')}) and so started a new line, went in behind the best price ({share('deeper')}), rested for "
            f"more than {meta['max_life_s']:.0f} s ({share('old')}), or were cut back or still open at the end "
            f"({pct((cover['partly cancelled'][1] + cover['still open'][1]) / all_traded)})."
        ),
        "",
        "## What each fill model gets right",
        "",
        R.table(
            [
                {
                    "fill model": LABEL[k],
                    "right shares, right moment": pct(real[k]["exact"], interval=True),
                    "traded, but the model says no fill": pct(real[k]["missed"]),
                    "reported fills that never happened": pct(real[k]["phantom"]),
                    "fills reported per real one": f"{real[k]['fill_ratio']['mean']:.2f}",
                    "filled or not is wrong, all orders": pct(real[k]["wrong"], 2),
                }
                for k in ("touch", "through", "fifo", "n=1", "n=2", "n=3", PUBLISHED, MATCHED, "known")
            ]
        ),
        "",
        "The first two columns count orders that traded, the third the fills a model reports. The last one counts all tested "
        f"orders; a model that never fills would get {pct(res['never_fills'])} of them wrong. Brackets are 95% intervals in "
        "which a day is one observation. *Size match* is the rule of Firoozye and Treleaven (2026), described below. *Every "
        "cancel known* is the L2 model given the true position of each cancelled order, the best any rule for L2 data could "
        "do.",
        "",
        mp.picture("j_real_orders", "Share of real fills each fill model reproduces, all stocks and by stock"),
        "",
        (
            "The L2 models are told one thing that the owner of an order would know: their own order is still resting. "
            "So its shares are not counted as standing behind it, and no cancel is blamed on it. Without that, pro "
            f"rata falls to {pct(res['blind']['n=1']['exact'])} and the size and age rule to "
            f"{pct(res['blind'][MATCHED]['exact'])}."
        ),
        "",
        R.table(
            [
                {
                    "stock": t,
                    "tick": v["tick_class"].replace("-tick", ""),
                    "orders tested on": v["joined"],
                    **{LABEL[k]: pct(v[k]["exact"]) for k in ("touch", "n=1", PUBLISHED, PLAIN, MATCHED, "fifo")},
                }
                for t, v in sorted(stocks.items(), key=lambda x: (x[1]["tick_class"] != "large-tick", x[0]))
            ],
            formats={"orders tested on": "{:,.0f}"},
        ),
        "",
        "Right shares at the right moment, by stock. The queue matters most, and guessing it is hardest, where the "
        "tick is large and the lines are long.",
        "",
        "## What the queue model misses",
        "",
        (
            f"{pct(why['traded_better'] / why['traded'], 2)} of the real fills traded at a better price than the order showed. "
            "An order that would lock another exchange's quote is displayed one tick away and ranked at its real limit: "
            "[in NASDAQ's example](https://www.govinfo.gov/content/pkg/FR-2015-03-26/pdf/2015-06891.pdf) an order to buy at "
            "$11 shows $10.99, and a seller at $11 gets $11. Nobody reached the line at $10.99, so a copy standing there "
            "rightly gets nothing. The feed gives the real price only when the trade prints "
            "([message C](https://nasdaqtrader.com/content/technicalsupport/specifications/dataproducts/NQTVITCHspecification.pdf)). "
            f"That explains {pct(why['better'] / lost, 0)} of the fills the queue model does not reproduce."
        ),
        "",
        (
            f"The other {pct(why['out_of_view'] / lost, 0)} stood at a price that left the ten visible levels, where the model "
            + (
                "stops following an order. Nothing else is left."
                if why["other"] == 0
                else f"stops following an order; {pct(why['other'] / lost, 1)} have some other reason."
            )
            + " Leaving out the orders that traded at a better price, the queue model reproduces "
            f"{pct(1 - (lost - why['better']) / (why['traded'] - why['traded_better']))} of the real fills."
        ),
        "",
        (
            "Up to version 1.1 my converter wrote those trades at the displayed price, so every simulator filled orders at a "
            "price where nothing had traded. This comparison is what brought it to light."
        ),
        "",
        (
            f"The queue itself keeps its order almost always. {late:,} of {q['executions']:,} executions at the displayed "
            f"price went to an order while an older one was still waiting there, {'all' if len(jumped) == 1 else 'the most'} "
            f"of them in {jumped[0]}." + _raw_text(res["raw"])
        ),
        "",
        "## A better guess from the same feed",
        "",
        "With L2 data, the size at our price drops and nobody says whether the order that left stood in front of us. "
        "The usual rules look at our position only: pro rata, or a power of it. The feed shows two more things: how "
        "large every earlier addition was, and when it came.",
        "",
        "[Firoozye and Treleaven (2026)](https://arxiv.org/abs/2612.36065) use the size. If the shares that "
        "leave match one of the last 32 additions since our order joined, the cancel was almost surely behind us; if "
        "not, it was in front. Their rule takes 2.5% of a matched cancel and 95.3% of any other from in front of us, "
        "two constants fitted on AAPL.",
        "",
        "`markout.lob.l2` starts from the same idea and keeps a guessed queue for each price, with every order that joined "
        "and the ones in front of us in it too. When c shares leave without a trade, it looks for the orders of exactly c "
        f"shares and draws one of them, with probability proportional to 1 / ({TAU:g} s + age). If the order it draws joined "
        "after us, we do not move up. The shape follows the measured cancel rate, which falls about like one over the age; "
        f"the {TAU:g} s only keep the weight of a brand-new order finite. " + _example(),
        "",
        "Three facts about cancels make both rules work:",
        "",
        R.bullets(
            [
                f"{pct(cancels['whole'] / cancels['n'])} of the {cancels['n']:,} cancels removed all that was left of an order, "
                "so the size that leaves is nearly always the size that once joined.",
                f"Young orders leave first. An order between 0.1 and 0.18 s old is pulled at a rate of "
                f"{rate[0.1]:.1f} per second, one between 10 and 18 s old at {rate[10.0]:.2f} per second.",
                f"So most cancels come from the back. Averaged over stock-days, {pct(depth, 0)} of the rest of the queue "
                f"stood in front of the order that left, from {pct(front[low], 0)} in {low} to {pct(front[high], 0)} in "
                f"{high}; pro rata assumes 50%. A power n assumes n / (n + 1), so the right n differs by stock. And no power "
                f"has the right shape: on the average stock-day {pct(seen[0], 0)} of the cancelled shares were first in line, "
                f"and {pct(1 - seen[-2], 0)} in the last twentieth of the queue.",
            ]
        ),
        "",
        mp.picture("j_cancels", "Cancel rate by age, and where in the queue cancels come from"),
        "",
        (
            f"The rule names exactly the right order for {pct(cancels['right_order'] / cancels['n'], 0)} of all "
            "cancels. It does not need to do better than that: what counts for a fill is only whether the order stood "
            "in front of us or behind."
        ),
        "",
        "## Every setting, judged twice",
        "",
        "The left half of the table uses the real orders. The right half uses the hypothetical orders of reports 07 "
        f"and 08 ({meta['grid_orders']:,} of them: 100 shares on both sides every 5 s, resting up to 60 s) with the "
        "order-level queue as the truth, averaged over stock-days.",
        "",
        R.table(
            [
                {
                    "L2 setting": setting(k),
                    "real: right shares and moment": pct(real[k]["exact"]),
                    "real: fills per real one": f"{real[k]['fill_ratio']['mean']:.2f}",
                    "real: wrong outcome": pct(real[k]["wrong"], 2),
                    "hypothetical: fill rate error (pp)": f"{grid[k]['bias_pp']['mean']:+.2f}",
                    "hypothetical: wrong outcome": pct(grid[k]["wrong"], 2),
                    "10-s markout error (bps)": f"{grid[k]['abs_dmk_bps']['mean']:.3f}",
                }
                for k in SHOWN
            ]
        ),
        "",
        mp.picture("j_l2_settings", "Wrong outcomes of every L2 setting, on real and on hypothetical orders"),
        "",
        (
            f"To be fair to the power rule, I let it choose the n with the fewest wrong outcomes on the other "
            f"{len(days) - 1} days and scored it on the day left out. It picks {picked('real')} on the real orders and "
            f"{picked('grid')} on the hypothetical ones, every time. The size and age rule reproduces "
            f"{100 * gain['exact']['mean']:.1f} points more of the real fills "
            f"[{100 * gain['exact']['lo']:.1f}, {100 * gain['exact']['hi']:.1f}], and wrong outcomes fall from "
            f"{pct(best['real']['wrong'], 2)} to {pct(real[MATCHED]['wrong'], 2)} on the real orders and from "
            f"{pct(best['grid']['wrong'], 2)} to {pct(grid[MATCHED]['wrong'], 2)} on the hypothetical ones. (On exact fills "
            f"alone the best power is {max(POWER_KEYS, key=lambda k: real[k]['exact']['mean']).replace('=', ' = ').replace('inf', '∞')}, "
            f"with {pct(max(real[k]['exact']['mean'] for k in POWER_KEYS))}.)"
        ),
        "",
        "What each step adds, on top of the published rule:",
        "",
        R.bullets(
            [
                f"**Taking a match at its word** (0 and 1 in place of the two constants): {pct(real[PUBLISHED]['exact'])} to "
                f"{pct(real[PLAIN]['exact'])} of the real fills. Its constants were fitted to the error in queue position, not "
                "to fills. Letting it choose among nine pairs, for each stock by itself and on the other days, gives "
                f"{pct(sizes['real']['exact'])}.",
                f"**Remembering every addition** instead of the last 32: {pct(real[ALL_SIZES]['exact'])} of the real fills, and "
                f"on the hypothetical orders, which rest longer, wrong outcomes fall from {pct(grid[PLAIN]['wrong'], 2)} to "
                f"{pct(grid[ALL_SIZES]['wrong'], 2)}.",
                f"**The age, and a queue that also knows who traded**: {pct(real[MATCHED]['exact'])}, which is "
                f"{points(aged['exact'])} points. On the hypothetical orders wrong outcomes change by "
                f"{points(aged['grid_wrong'], 3)} points, to {pct(grid[MATCHED]['wrong'], 2)}.",
            ]
        ),
        "",
        (
            "So most of the gain is their idea plus a longer memory; the age matters for the last step on real orders."
            + (
                f" In {R.join(beaten)} it does not even help there: the size match with 0 and 1 reproduces more fills than the "
                "size and age rule."
                if beaten
                else ""
            )
            + f" On markouts, the size and age rule is off by {grid[MATCHED]['abs_dmk_bps']['mean']:.3f} bps, much less than "
            f"pro rata ({grid['n=1']['abs_dmk_bps']['mean']:.2f}), but powers of 3 and 5 come close "
            f"({grid['n=3']['abs_dmk_bps']['mean']:.3f} and {grid['n=5']['abs_dmk_bps']['mean']:.3f})."
        ),
        "",
        (
            f"Its one number, τ, hardly matters: from {TAUS[0] * 1e9:g} ns, one step of the feed's clock, to {TAUS[-1]:g} s the "
            f"share of real fills reproduced stays between {pct(min(exact_by_tau))} and {pct(max(exact_by_tau))}. I kept {TAU:g} s, which "
            "is not the best value in either half of the table. The rule draws at random; another seed changes the "
            f"outcome of {pct(res['seed_flips'])} of the hypothetical orders."
        ),
        "",
        "## What to use",
        "",
        R.bullets(
            [
                "With order ids: the FIFO queue.",
                'With depth and trades only: the size and age rule (`simulate(..., "l2", cancels=match_cancels(...))`).',
                "If you want something you can add in a few lines: the size match with 0 and 1 and no limit on the memory "
                '(`simulate(..., "l2", cancels=match_sizes(messages, last=None))`).',
                "If your backtester only offers a power rule: n = 2 or 3. Pro rata overstates the fill rate of the "
                f"hypothetical orders by {grid['n=1']['bias_pp']['mean']:.1f} percentage points; n = 3 is off by "
                f"{max(abs(grid['n=3']['bias_pp']['mean']), 0.01):.2f} or less.",
                "Never touch fills, for any stock here.",
            ]
        ),
        "",
        "## Earlier work",
        "",
        "The problem is old. [Rigtorp (2013)](https://rigtorp.se/2013/06/08/estimating-order-queue-position.html) "
        "describes pro rata and other functions of the position, and "
        "[hftbacktest](https://hftbacktest.readthedocs.io/en/latest/order_fill.html) ships several of them, the power "
        "rule used here included. [Databento](https://databento.com/blog/getting-queue-position-from-l2-and-order-book-data) "
        "compares such a rule with the order-level answer for one futures order. "
        "[Gu et al. (2013)](https://arxiv.org/abs/1112.6085) measured where in the queue cancels happen on the Shenzhen "
        "exchange, and found fewer near the front than further back. "
        "[Danait, Zamora and Boier (2026)](https://arxiv.org/abs/2609.13597) show how much the assumption matters: on "
        "two Tokyo stocks, passive completion moves by 7 to 8 percentage points between cancels from the front and "
        "from the back. [Lejmi (2026)](https://arxiv.org/abs/2610.26789) removes a random order for want of anything "
        "that favours one position.",
        "",
        "Closest to this report is [Firoozye and Treleaven (2026)](https://arxiv.org/abs/2612.36065), which came out "
        "on 22 December 2026, days before this report. It shows that the size of a cancel says most about where it "
        "came from, trains small models on order-level data, and measures the error in the estimated queue position "
        "on 71 US stocks and the E-mini S&P 500 future. "
        "Its trained models beat its two-constant rule there; I did not rebuild them. What it leaves open is what "
        "this report measures: whether the fills come out right. I found no other test of these rules on many real "
        "fills, though I may have missed one.",
        "",
        "## Limitations",
        "",
        R.bullets(
            [
                f"Orders that rested for more than {meta['max_life_s']:.0f} s are left out, as the orders of the other reports "
                "rest no longer. They are harder to follow, so leaving them out flatters every rule. With them, the queue model "
                f"is at {pct(old['fifo']['exact'])}, size and age at {pct(old[MATCHED]['exact'])} and pro rata at "
                f"{pct(old['n=1']['exact'])}. In {slowest} the last two fall from {pct(stocks[slowest][MATCHED]['exact'], 0)} to "
                f"{pct(stocks[slowest]['old'][MATCHED]['exact'], 0)} and from {pct(stocks[slowest]['n=1']['exact'], 0)} to "
                f"{pct(stocks[slowest]['old']['n=1']['exact'], 0)}. The ranking stays the same.",
                "A copy leaves when its real order does, so "
                f"{'practically every share' if own['copies'] > 0.999 else pct(own['copies']) + ' of the shares'} it gets "
                "comes from an execution at its own price. The orders of reports 07 and 08 stay on when the others have gone. Of "
                "the shares the queue "
                f"model gives them, {pct(1 - own['grid'], 0)} went past them (from {pct(1 - by_stock[kept], 0)} in {kept} to "
                f"{pct(1 - by_stock[passed], 0)} in {passed}): a trade beyond their price, a new order against them, or a hidden "
                "trade when no displayed order was left. Real orders cannot test those rules, since nothing goes past an "
                "order that is really there. They follow from the exchange's priority rules, and "
                "[a test](../tests/test_lob_counterfactual.py) checks them on a synthetic exchange that runs twice, without "
                "our order and with it.",
                "The size and age rule needs a feed with one update per event. On a feed that sends snapshots, several "
                "orders merge into one change and the sizes say much less. That is not tested here; Firoozye and "
                "Treleaven find that merging updates over 1 ms already triples the error in queue position.",
                "The owners of the real orders chose when to pull them, often because they saw a trade coming. The "
                "copies inherit those lifetimes, so this tests the queue, not a trading rule.",
                "The copies have no market impact, and these are NASDAQ's own sample days: ten stocks, one exchange, "
                "2019 to 2021.",
            ]
        ),
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m markout.lob.real_orders", description=__doc__.split("\n\n")[0])
    ap.add_argument("--days", nargs="*", help="default: every converted ITCH day")
    ap.add_argument("--jobs", type=int, default=2, help="stock-days at a time (each needs up to 1 GB)")
    ap.add_argument("--raw", action="store_true", help="rerun the check on the raw ITCH files (about a minute each)")
    ap.add_argument("--from-results", action="store_true", help=f"rewrite the report from results/{NAME}.json")
    a = ap.parse_args(argv)
    saved: dict[str, Any] | None = results.load(NAME)
    if a.from_results:
        if saved is None:
            raise SystemExit("no saved results: run `python -m markout.lob.real_orders` first")
        cells = saved["cells"]
    else:
        if not cpp_available():
            raise SystemExit("build the C++ engine first (`make cpp`): the Python reference would take days")
        days = a.days or lobster.itch_days()
        if not days:
            raise SystemExit("no converted ITCH days: run `python -m markout.lob.itch <file>` first")
        cells = collect(days, jobs=a.jobs)
    raw = saved["raw"] if saved else []
    if a.raw:
        with ProcessPoolExecutor(a.jobs) as pool:
            raw = list(pool.map(check_raw, RAW))
    res = summarize(cells, raw)
    figures(res)
    results.save(NAME, res)
    R.write("09_real_orders", write(res))
    print("wrote reports/09_real_orders.md")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
