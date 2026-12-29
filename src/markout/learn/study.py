"""Study 10: which fills should a model learn from?

A model that decides when to post a passive order learns from examples, and the examples come out of a fill
simulator. This study trains the same models on the fills of four simulators (`markout.learn.data.LABELS`) and
lets each of them trade in the real queue of days it has not seen.

The ten days are cut into five blocks of two neighbouring days. Each block is predicted by models trained on
seven of the other days, earlier and later ones; the eighth, next to the block, decides when training stops. One
check uses earlier days only (`trees-past`).

    python -m markout.learn.study --prepare              # inputs and labels of every stock-day
    python -m markout.learn.study --train trees          # one kind of model at a time, each in its own process
    python -m markout.learn.study --train net
    python -m markout.learn.study                        # score what is there -> reports/10_labels.md

Training keeps one file per model, label and block, so an interrupted run picks up where it stopped.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from markout import plotting as mp
from markout import reporting as R
from markout import results
from markout.evaluation.days import jackknife_ci, mean_ci
from markout.learn import data as D
from markout.learn.models import CLIP, Data, Network, Table, Trees
from markout.lob import lobster
from markout.lob.markouts import HORIZONS, MAX_WAIT, order_markouts, sample_orders
from markout.lob.multiday import TICKERS

NAME = "labels"
BLOCK = 2  # neighbouring days that are tested together
GPU_SHARE = 0.3  # of the memory the system would let us use: an error is better than a frozen computer

QUEUE = D.LABELS.index("fifo")
REBATE = 0.2  # cents a share, paid to the side that rests; in the usual range on NASDAQ
SHARES = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0)  # of all possible orders, best predictions first
BINS = 10  # groups of equal size, by prediction
MEASURES = ("posted", "queue", "promise", "queue_spreads", "promise_spreads")  # taken without and with the rebate
AT_MARK = f"mk_{D.MARK:g}_bps"  # the markout that values an order, as `order_markouts` names it

PAST = "trees-past"
KINDS: dict[str, Callable[[], Table | Trees | Network]] = {
    "table": Table,
    "trees": Trees,
    "net": Network,
    "plain": lambda: Network(messages=False),
    # other settings, only to see whether the answer depends on them
    "trees-500": lambda: Trees(smallest_leaf=500),
    "trees-10000": lambda: Trees(smallest_leaf=10_000),
    "net-64": lambda: Network(width=64),
    PAST: Trees,
}
PLANNED = ("fifo", "touch")
LESSONS = {"table": D.LABELS, "trees": (*D.LABELS, *D.MIXED, *D.PULLED), "plain": ("fifo",)}  # the others: PLANNED


def blocks(days: list[str], past: bool = False) -> list[tuple[list[str], str, list[str]]]:
    """(training days, the day that stops the training, test days) for every block. `past`: only days before the test
    days train, which leaves the first blocks with too few."""
    out = []
    for k in range(0, len(days), BLOCK):
        test = days[k : k + BLOCK]
        stop = days[k - 1] if k else days[k + BLOCK]
        out.append(([d for d in days if d != stop and d not in test and not (past and d > stop)], stop, test))
    return out


def judge(label: str) -> str:
    """The queue in which a model that learned from `label` is scored: with orders that are pulled if its own were."""
    return "fifo-pulled" if label in D.PULLED else "fifo"


def keys(days: list[str]) -> list[tuple[int, str, str | None]]:
    return [(k, ticker, d) for d in days for k, ticker in enumerate(TICKERS) if D.path(ticker, d).exists()]


def saved(kind: str, label: str, block: int) -> Path:
    return D.STORE / "predictions" / f"{kind}_{label}_{block}.npz"


def train(kind: str, labels: tuple[str, ...], days: list[str]) -> None:
    """Fit one kind of model on every block and label that has no predictions yet."""
    reads = kind.startswith("net")
    if reads or kind == "plain":
        import torch

        if torch.backends.mps.is_available():
            torch.mps.set_per_process_memory_fraction(GPU_SHARE)
    for b, (learn, stop, test) in enumerate(blocks(days, kind == PAST)):
        todo = [x for x in labels if not saved(kind, x, b).exists()]
        if not todo or len(learn) < 3:
            continue
        a, c = Data.gather(keys(learn), reads), Data.gather(keys([stop]), reads)
        fitted = []
        for label in todo:
            t0 = time.perf_counter()
            model = KINDS[kind]()
            model.fit(a, c, label)
            fitted.append((label, model, time.perf_counter() - t0))
        n = len(a)
        del a, c
        z = Data.gather(keys(test), reads)
        for label, model, took in fitted:
            value, filled = model.predict(z)
            out = saved(kind, label, b)
            out.parent.mkdir(parents=True, exist_ok=True)
            history = np.array(getattr(model, "history", []), dtype=float)
            np.savez(out, value=value.astype(np.float32), filled=filled.astype(np.float32), history=history)
            print(
                f"{kind} on {label} fills, block {b + 1}: {n:,} orders to learn from, {len(z):,} to predict, "
                f"posts {100 * float((value.mean(0) > 0).mean()):.1f}%  ({took:.0f}s)",
                flush=True,
            )


# ------------------------------------------------------------------------------------- scores
def measure(o: D.Orders, value: np.ndarray, filled: np.ndarray, label: str, usual: list[tuple[float, ...]]) -> dict:
    """What one model did on one stock-day. `value` and `filled` are its predictions, a row per seed, and `label` names
    the simulator it learned from. An order it does not post counts as 0. `usual` holds two forecasts that know nothing
    about the order, both from the days the model learned from: the average value and filled share in the queue of all
    stocks together, and of this stock. R2 is measured against them."""
    n = len(o)
    true, true_filled = D.lesson(o.value, o.filled, judge(label))
    own, own_filled = D.lesson(o.value, o.filled, label)
    guess, share = value.mean(0), filled.mean(0)
    post = guess > 0
    rebate = REBATE * 2.0 ** o.x[:, D.FEATURES.index("tick in bps")]  # cents a share in bps of the price
    paid = guess + rebate * share > 0
    best = np.argsort(-guess, kind="stable")
    y, bins = np.clip(true / o.scale, -CLIP, CLIP), np.array_split(best, BINS)
    return {
        "posted": float(post.mean()),
        "queue": float((true * post).sum() / n),
        "promise": float((own * post).sum() / n),
        "queue_spreads": float((true / o.scale * post).sum() / n),  # in usual half-spreads of the stock
        "promise_spreads": float((own / o.scale * post).sum() / n),
        "filled": float((true_filled * post).sum() / n),
        "says_filled": float(share.mean()),
        "seeds": [float((true * (v > 0)).sum() / n) for v in value],
        "top": [float(true[best[: max(round(s * n), 1)]].sum() / n) for s in SHARES],
        "bins": [[float(guess[b].mean()), float(true[b].mean())] for b in bins if len(b)],
        "miss": float(((y - guess / o.scale) ** 2).mean()),
        **{f"miss_{k}": float(((y - u[0]) ** 2).mean()) for k, u in zip(("usual", "own"), usual)},
        "paid": {
            "posted": float(paid.mean()),
            "queue": float(((true + rebate * true_filled) * paid).sum() / n),
            "promise": float(((own + rebate * own_filled) * paid).sum() / n),
            "queue_spreads": float(((true + rebate * true_filled) / o.scale * paid).sum() / n),
            "promise_spreads": float(((own + rebate * own_filled) / o.scale * paid).sum() / n),
        },
    }


def mistakes(o: D.Orders) -> dict:
    """The two mistakes of touch fills on one stock-day. They fill orders the queue never reaches (`only`), and they fill the
    others (`both`) whole and at an earlier moment. How many orders there are of each kind, how many shares were filled and
    what they earned, all per possible order, so that parts add up: the touch average minus the queue average is
    `only_told` + `both_told` - `both_true`. `both_more` is the part of `both_told` that belongs to shares the queue did not
    fill."""
    k = D.LABELS.index("touch")
    touch, queue, told, true = o.filled[:, k], o.filled[:, QUEUE], o.value[:, k], o.value[:, QUEUE]
    only, both = (touch > 0) & (queue == 0), (touch > 0) & (queue > 0)
    return {
        "only": float(only.mean()),
        "both": float(both.mean()),
        "only_filled": float((touch * only).mean()),
        "both_filled_told": float((touch * both).mean()),
        "both_filled_true": float((queue * both).mean()),
        "only_told": float((told * only).mean()),
        "both_told": float((told * both).mean()),
        "both_true": float((true * both).mean()),
        "both_more": float((told * both * (1 - queue / np.maximum(touch, 1e-9))).mean()),
    }


def mistakes_later(job: tuple[str, str]) -> dict:
    """More about the same two groups, from the raw day. What they earned after each markout horizon, per possible order.
    Where the best price stood when the invented orders ended: still at ours (`stays`), beyond it so that we would have
    gained (`away`), or behind it. And the orders that fill in both: how many touch fills complete before the queue does,
    by 0.1 s at most (`short`) and by more than the markout horizon (`long_ahead`), and how many the queue fills only in
    part (`in_part`). For the ones far ahead: what touch books and what the queue pays (`long_told`, `long_true`), the
    difference (`long`), and in how many the best price is past ours once the queue has filled us (`long_past`)."""
    day, ticker = job
    d = lobster.load_day(ticker, day)
    sample = sample_orders(d)
    marks = order_markouts(d, sample, ("touch", "fifo"))
    touch, queue = (marks[marks["model"] == x].reset_index(drop=True) for x in ("touch", "fifo"))
    only = ((touch["filled_qty"] > 0) & (queue["filled_qty"] == 0)).to_numpy()
    both = ((touch["filled_qty"] > 0) & (queue["filled_qty"] > 0)).to_numpy()

    def worth(m: Any, name: str) -> np.ndarray:
        return (m[name] * m["fill_frac"]).fillna(0.0).to_numpy()

    def beyond(k: np.ndarray, times: np.ndarray) -> np.ndarray:
        """How far the best price on the side of orders `k` stands beyond theirs; above zero, they gained."""
        o, at = sample.orders, lobster.state_index(d.messages.time, times)
        best = np.where(o.side[k] > 0, d.book.bid_price[at, 0], d.book.ask_price[at, 0])
        return o.side[k] * (best - o.price[k])

    gone = beyond(np.arange(len(only)), sample.decision_time + MAX_WAIT)
    lead = (queue["fill_time"] - touch["fill_time"]).to_numpy()
    far = np.flatnonzero(both & (lead > D.MARK))
    told, true = (worth(m, AT_MARK)[far].sum() / len(only) for m in (touch, queue))
    return {
        "day": day,
        "ticker": ticker,
        "only": float(only.mean()),
        "both": float(both.mean()),
        "both_filled": float((queue["fill_frac"] * both).mean()),
        "only_told": [float((worth(touch, f"mk_{h:g}_bps") * only).mean()) for h in HORIZONS],
        "both_true": [float((worth(queue, f"mk_{h:g}_bps") * both).mean()) for h in HORIZONS],
        **{k: float((only & z).mean()) for k, z in (("stays", gone == 0), ("away", gone > 0), ("behind", gone < 0))},
        "early": float((both & (lead > 0)).mean()),
        "short": float((both & (lead > 0) & (lead <= 0.1)).mean()),
        "long_ahead": len(far) / len(only),
        "long_told": float(told),
        "long_true": float(true),
        "long": float(told - true),
        "long_past": float((beyond(far, queue["fill_time"].to_numpy()[far]) < 0).sum() / len(only)),
        "in_part": float((both & (queue["fill_frac"] < 1)).mean()),
    }


def collect(days: list[str]) -> list[dict]:
    """One record per stock-day with the scores of every model that has predictions for it."""
    cells = []
    for b, (learn, _, test) in enumerate(blocks(days)):
        past = Data.gather(keys(learn), messages=False)
        targets = {q: past.target(q) for q in {judge(x) for x in D.COLUMNS}}
        found = [(k, x) for k in KINDS for x in (*D.COLUMNS, *D.MIXED) if saved(k, x, b).exists()]
        guesses = {}
        for kind, label in found:
            with np.load(saved(kind, label, b)) as f:
                guesses[kind, label] = (f["value"].astype(np.float64), f["filled"].astype(np.float64))
        at = 0
        for k, ticker, day in keys(test):
            usual = {
                q: [tuple(float(y[z].mean()) for y in t) for z in (slice(None), past.stock == k)]
                for q, t in targets.items()
            }
            o = D.load(ticker, str(day), messages=False)
            here = slice(at, at + len(o))
            at += len(o)
            rebate = REBATE * 2.0 ** o.x[:, D.FEATURES.index("tick in bps")]
            cells.append(
                {
                    "day": day,
                    "ticker": ticker,
                    "orders": len(o),
                    "mistakes": mistakes(o),
                    "half_spread_bps": float(o.scale.mean()),
                    "tick_bps": float(rebate.mean() / REBATE),
                    "always": {x: float(o.value[:, c].mean()) for c, x in enumerate(D.COLUMNS)},
                    "fills": {x: float(o.filled[:, c].mean()) for c, x in enumerate(D.COLUMNS)},
                    "always_paid": {
                        x: float((o.value[:, c] + rebate * o.filled[:, c]).mean()) for c, x in enumerate(D.COLUMNS)
                    },
                    "models": {
                        f"{kind}/{label}": measure(o, v[:, here], f[:, here], label, usual[judge(label)])
                        for (kind, label), (v, f) in guesses.items()
                    },
                }
            )
    return cells


def pick(*path: str | int) -> Callable[[dict], float]:
    """Reads one nested entry of a record: pick("models", "trees/fifo", "queue")."""

    def get(record: dict) -> float:
        out: Any = record
        for step in path:
            out = out[step]
        return out

    return get


class Scores:
    """Averages over stock-days, each with the same weight, and 95% intervals in which a day is one observation."""

    def __init__(self, cells: list[dict]):
        self.cells, self.days = cells, sorted({c["day"] for c in cells})
        self.tickers = [t for t in TICKERS if any(c["ticker"] == t for c in cells)]
        self.models = [m for m in cells[0].get("models", {}) if all(m in c["models"] for c in cells)]

    def mean(self, get: Callable[[dict], float], day: str = "", stock: str = "", without: str = "") -> float:
        """Over all stock-days, over those of one day or stock, or over all but those `without` one."""
        return float(
            np.mean(
                [
                    get(c)
                    for c in self.cells
                    if day in ("", c["day"]) and stock in ("", c["ticker"]) and without not in (c["day"], c["ticker"])
                ]
            )
        )

    def daily(self, get: Callable[[dict], float], stock: str = "", without: str = "") -> np.ndarray:
        return np.array([self.mean(get, d, stock, without) for d in self.days])

    def ci(self, get: Callable[[dict], float], stock: str = "", without: str = "") -> dict:
        return mean_ci(self.daily(get, stock, without))

    def ratio(self, above: Callable[[dict], float], below: Callable[[dict], float], without: str = "") -> dict:
        """One average divided by another, such as bps per filled share."""
        a, b = self.daily(above, without=without), self.daily(below, without=without)
        return jackknife_ci(lambda k: a[k].sum() / b[k].sum(), len(self.days))

    def model(self, m: str, worst: str) -> dict:
        """The scores of one model over all stock-days, by stock, and for its best orders also without the stock `worst`."""

        def at(*path: str | int) -> Callable[[dict], float]:
            return pick("models", m, *path)

        def explained(usual: str) -> dict:  # R2 = 1 - the squared error / that of a forecast without inputs
            a, b = self.daily(at("miss")), self.daily(at(usual))
            return jackknife_ci(lambda k: 1 - a[k].sum() / b[k].sum(), len(self.days))

        return {
            **{k: self.ci(at(k)) for k in (*MEASURES, "filled", "says_filled")},
            "paid": {k: self.ci(at("paid", k)) for k in MEASURES},
            "r2": explained("miss_usual"),
            "r2_own": explained("miss_own"),
            "seeds": np.mean([c["models"][m]["seeds"] for c in self.cells], axis=0).tolist(),
            "top": [self.ci(at("top", k)) for k in range(len(SHARES))],
            "top_rest": [self.ci(at("top", k), without=worst) for k in range(len(SHARES))],
            "bins": np.mean([c["models"][m]["bins"] for c in self.cells], axis=0).tolist(),
            "by_stock": {
                t: {
                    **{k: self.ci(at(k), t) for k in (*MEASURES, "says_filled")},
                    "paid": {k: self.ci(at("paid", k), t) for k in MEASURES},
                }
                for t in self.tickers
            },
        }

    def versus(self, a: str, b: str, worst: str) -> dict:
        """Model a minus model b on the same orders, also without the stock `worst`, and how much the difference depends on
        one seed, one stock or one day."""

        def gap(*path: str | int) -> Callable[[dict], float]:
            one, other = pick("models", a, *path), pick("models", b, *path)
            return lambda c: one(c) - other(c)

        queue, paid = gap("queue"), gap("paid", "queue")
        seeds = min(len(self.cells[0]["models"][m]["seeds"]) for m in (a, b))
        return {
            "a": a,
            "b": b,
            **{
                part: {
                    "queue": self.ci(queue, without=out),
                    "paid": self.ci(paid, without=out),
                    "top": [self.ci(gap("top", k), without=out) for k in range(len(SHARES))],
                }
                for part, out in (("all", ""), ("rest", worst))
            },
            "seeds": [self.mean(gap("seeds", k)) for k in range(seeds)],
            "by_stock": {t: {"queue": self.ci(queue, t), "paid": self.ci(paid, t)} for t in self.tickers},
            "without": {
                x: {"queue": self.mean(queue, without=x), "paid": self.mean(paid, without=x)}
                for x in (*self.tickers, *self.days)
            },
        }


def summarize(cells: list[dict], later: list[dict]) -> dict:
    z, marks = Scores(cells), Scores(later)
    lost = {t: z.mean(pick("models", "trees/touch", "queue"), stock=t) for t in z.tickers}
    worst = min(z.tickers, key=lost.__getitem__)
    paid = {
        t: z.ci(lambda c: c["models"]["trees/touch"]["paid"]["queue"] - c["models"]["trees/touch"]["queue"], t)
        for t in z.tickers
    }
    pairs = [(f"{k}/fifo", f"{k}/{x}") for k in KINDS for x in (*D.LABELS, *D.MIXED) if x != "fifo"]
    pairs += [("net/fifo", f"{k}/fifo") for k in ("trees", "table", "plain")]
    pairs += [("trees/fifo", "table/fifo"), ("trees/fifo-pulled", "trees/touch-pulled")]
    late = [c for c in cells if {f"{PAST}/fifo", f"{PAST}/touch"} <= c["models"].keys()]
    parts = {
        "always": lambda c: c["always"]["touch"] - c["always"]["fifo"],
        "invented": pick("mistakes", "only_told"),
        "more": pick("mistakes", "both_more"),
        "early": lambda c: c["mistakes"]["both_told"] - c["mistakes"]["both_true"] - c["mistakes"]["both_more"],
        "long": pick("long"),
    }
    return {
        "meta": {
            "days": z.days,
            "tickers": z.tickers,
            "orders": sum(c["orders"] for c in cells),
            "blocks": [{"learn": a, "stop": b, "test": c} for a, b, c in blocks(z.days)],
            "shares": SHARES,
            "rebate_cents": REBATE,
            "worst": worst,  # the stock where the model that learned from touch fills loses most
            # the others that a rebate makes clearly worse for it, by more than a hundredth of a basis point
            "worst_paid": [t for t in z.tickers if t != worst and paid[t]["hi"] < -0.01],
        },
        **{
            part: {x: {"all": z.ci(pick(part, x)), "rest": z.ci(pick(part, x), without=worst)} for x in D.COLUMNS}
            for part in ("always", "always_paid", "fills")
        },
        "mistakes": {k: z.ci(pick("mistakes", k)) for k in cells[0]["mistakes"]},
        # the gap between the two averages, and what each mistake adds to it
        "gap": {
            k: {"all": s.ci(get), "rest": s.ci(get, without=worst)}
            for k, get, s in ((k, get, marks if k == "long" else z) for k, get in parts.items())
        },
        "per_share": {  # bps per filled share
            k: z.ratio(pick("mistakes", a), pick("mistakes", b))
            for k, a, b in (
                ("invented", "only_told", "only_filled"),
                ("told", "both_told", "both_filled_told"),
                ("real", "both_true", "both_filled_true"),
            )
        },
        "horizons_s": HORIZONS,
        "later": {
            "invented": [marks.ratio(pick("only_told", i), pick("only")) for i in range(len(HORIZONS))],
            "real": [marks.ratio(pick("both_true", i), pick("both_filled")) for i in range(len(HORIZONS))],
            **{k: marks.ratio(pick(k), pick("only")) for k in ("stays", "away", "behind")},
            **{k: marks.ratio(pick(k), pick("both")) for k in ("early", "short", "long_ahead", "in_part")},
            **{k: marks.ratio(pick(k), pick("long_ahead")) for k in ("long_told", "long_true", "long_past")},
        },
        "stocks": {
            t: {
                **{
                    part: {x: z.mean(pick(part, x), stock=t) for x in D.COLUMNS}
                    for part in ("always", "always_paid", "fills")
                },
                "mistakes": {k: z.mean(pick("mistakes", k), stock=t) for k in cells[0]["mistakes"]},
                "stays": marks.mean(pick("stays"), stock=t) / max(marks.mean(pick("only"), stock=t), 1e-12),
                **{k: z.mean(pick(k), stock=t) for k in ("half_spread_bps", "tick_bps")},
            }
            for t in z.tickers
        },
        "models": {m: z.model(m, worst) for m in z.models},
        "versus": {f"{a} - {b}": z.versus(a, b, worst) for a, b in pairs if a in z.models and b in z.models},
        "past": {  # the later blocks, where enough earlier days exist to learn from those alone
            "days": Scores(late).days,
            **{k: Scores(late).versus(f"{k}/fifo", f"{k}/touch", worst)["all"] for k in ("trees", PAST)},
        }
        if late
        else None,
        "cells": cells,
        "later_cells": later,
    }


# ------------------------------------------------------------------------------------- figures
MODEL = {"table": "Table", "trees": "LightGBM", "net": "Network", "plain": "Network without messages"}
FILLS = {"touch": "touch", "through": "trade-through", "l2": "L2 estimate", "fifo": "real queue"}
MISTAKES = {
    "touch": "both (touch fills)",
    "invented": "only fills that never happen",
    "early": "only the wrong moment and size",
    "fifo": "none (real queue)",
}


def draw_stocks(res: dict) -> Callable:
    """What the touch backtest promised the model that learned from it, and what the queue paid, by stock."""
    tickers = sorted(res["meta"]["tickers"], key=lambda t: res["stocks"][t]["tick_bps"])

    def draw():
        fig, axes = mp.subplots(1, 2, w=7.2, h=3.9)
        for ax, paid, name in ((axes[0], False, "Without a rebate"), (axes[1], True, f"With {REBATE:g} cents a share")):
            for i, t in enumerate(tickers):
                v = res["models"]["trees/touch"]["by_stock"][t]
                v = v["paid"] if paid else v
                a, b = v["queue_spreads"]["mean"], v["promise_spreads"]["mean"]
                ax.plot([a, b], [i, i], lw=1.5, color=mp.ink("muted"), alpha=0.6, zorder=1)
                ax.plot(b, i, "o", ms=8, color=mp.series(1), mec=mp.surface(), mew=1.5, label="its own backtest")
                ax.plot(a, i, "o", ms=8, color=mp.series(0), mec=mp.surface(), mew=1.5, label="the real queue")
            ax.axvline(0, color=mp.baseline_color(), lw=0.9, zorder=0)
            ax.set_yticks(range(len(tickers)), tickers if ax is axes[0] else [""] * len(tickers), fontsize=9)
            ax.grid(True, axis="x")
            ax.grid(False, axis="y")
            ax.set_xlabel("per possible order, in usual half-spreads", fontsize=9)
            mp.title(ax, name)
        handles, names = axes[0].get_legend_handles_labels()
        mp.legend(axes[0], handles=handles[:2], labels=names[:2], loc="lower right", fontsize=8.5)
        return fig

    return draw


def draw_best(res: dict) -> Callable:
    """The average order among the best x% by prediction, for all stocks and without the one that decides most."""
    share = np.array(res["meta"]["shares"])

    def draw():
        fig, axes = mp.subplots(1, 2, w=7.2, h=3.7, sharey=True)
        for ax, part, name in (
            (axes[0], "top", f"All {len(res['meta']['tickers'])} stocks"),
            (axes[1], "top_rest", f"Without {res['meta']['worst']}"),
        ):
            for i, (m, style) in enumerate(
                (("trees/fifo", "-"), ("trees/touch", "--"), ("net/fifo", "-"), ("net/touch", "--")),
            ):
                kind, label = m.split("/")
                y = np.array([c["mean"] for c in res["models"][m][part]]) / share
                ax.plot(100 * share, y, style, lw=2, color=mp.series(i // 2), label=f"{MODEL[kind]}, {FILLS[label]}")
            ax.set_xscale("log")
            ax.set_xticks([1, 2, 5, 10, 20, 50, 100], ["1", "2", "5", "10", "20", "50", "100"])
            ax.minorticks_off()
            ax.axhline(0, color=mp.baseline_color(), lw=0.9, zorder=1)
            ax.set_xlabel("orders posted, best first (% of all)", fontsize=9)
            mp.title(ax, name)
        axes[0].set_ylabel("average result in the real queue (bps)", fontsize=9)
        mp.legend(axes[1], loc="upper left", bbox_to_anchor=(0, 0.9), fontsize=8)  # between the lines and zero
        return fig

    return draw


def figures(res: dict) -> None:
    mp.render("k_promise", draw_stocks(res))
    mp.render("k_best", draw_best(res))


# ------------------------------------------------------------------------------------- report
def bps(c: dict | float, digits: int = 3, interval: bool = True) -> str:
    """+0.117 [+0.091, +0.143], or +0.117 alone. What rounds to nothing carries no sign."""

    def one(x: float) -> str:
        text = f"{x:+.{digits}f}"
        return text if float(text) else text[1:]

    if not isinstance(c, dict):
        return one(c)
    return f"{one(c['mean'])} [{one(c['lo'])}, {one(c['hi'])}]" if interval else one(c["mean"])


def pct(x: dict | float, digits: int = 1) -> str:
    return f"{100 * (x['mean'] if isinstance(x, dict) else x):.{digits}f}%"


def _rows(res: dict, kinds: tuple[str, ...], paid: bool) -> list[dict]:
    """What each model promised and got, by the fills it learned from."""
    always = res["always_paid" if paid else "always"]
    out = [
        {
            "model": "post everything",
            "learned from": "",
            "orders posted": "100%",
            "its own backtest says": f"{bps(always['touch']['all'])} (touch)",
            "the real queue pays": bps(always["fifo"]["all"]),
        }
    ]
    for kind in kinds:
        for x in D.LABELS:
            m = res["models"].get(f"{kind}/{x}")
            if m is None:
                continue
            v = m["paid"] if paid else m
            out.append(
                {
                    "model": MODEL[kind],
                    "learned from": FILLS[x],
                    "orders posted": pct(v["posted"]),
                    "its own backtest says": bps(v["promise"]),
                    "the real queue pays": bps(v["queue"]),
                }
            )
    return out


def _planned(res: dict) -> list[dict]:
    """The comparisons fixed before the training, and the one with and without messages."""
    ten, half = SHARES.index(0.1), SHARES.index(0.5)
    out = []
    for name, pair in (
        ("LightGBM: learned from the queue minus from touch fills", "trees/fifo - trees/touch"),
        ("Network: learned from the queue minus from touch fills", "net/fifo - net/touch"),
        ("Both from the queue: network minus LightGBM", "net/fifo - trees/fifo"),
        ("Both from the queue: network with messages minus without", "net/fifo - plain/fifo"),
    ):
        v = res["versus"].get(pair)
        if v is None:
            continue
        rest = f"without {res['meta']['worst']}"
        out.append(
            {
                "comparison": name,
                "post when it looks good": bps(v["all"]["queue"], 4),
                f"{rest}": bps(v["rest"]["queue"], 4),
                "with the rebate": bps(v["all"]["paid"], 4),
                f"with the rebate, {rest}": bps(v["rest"]["paid"], 4),
                "best 10%": bps(v["all"]["top"][ten], 4),
                "best 50%": bps(v["all"]["top"][half], 4),
            }
        )
    return out


def write(res: dict) -> str:
    meta, models, versus, stocks = res["meta"], res["models"], res["versus"], res["stocks"]
    days, tickers, worst, spread = meta["days"], meta["tickers"], meta["worst"], meta["worst_paid"]
    touch, queue, net = models["trees/touch"], models["trees/fifo"], models["net/fifo"]
    gap, nets, plain = (
        versus[f"{a}/fifo - {b}"] for a, b in (("trees", "trees/touch"), ("net", "trees/fifo"), ("net", "plain/fifo"))
    )
    bad, parts, later, per = res["mistakes"], res["gap"], res["later"], res["per_share"]
    one = {x: models[f"trees/{x}"]["paid"]["queue"] for x in MISTAKES}
    ten, half, first = (meta["shares"].index(x) for x in (0.1, 0.5, 0.01))

    def each(m: str, k: int, part: str = "top") -> float:
        """The average result of the best x% by the model's own ranking, per order posted."""
        return models[m][part][k]["mean"] / meta["shares"][k]

    def leads(v: dict, part: str) -> str:
        return ", ".join(f"{bps(v[part]['top'][k], 4)} at {100 * meta['shares'][k]:.0f}%" for k in (ten, half))

    posted = {t: net["by_stock"][t]["posted"]["mean"] for t in tickers}
    two = sorted(tickers, key=lambda t: -posted[t])[:2]  # where the network posts most
    on_two = sum(posted[t] for t in two) / max(sum(posted.values()), 1e-12)
    other = [k for k, h in enumerate(res["horizons_s"]) if h != D.MARK]
    waits = R.join([f"{res['horizons_s'][k]:g}" for k in other])
    then = {k: R.join([bps(later[k][i], 2, False) for i in other]) for k in ("invented", "real")}
    left, paid_left = ([v[k] for v in gap["without"].values()] for k in ("queue", "paid"))
    tick = f"{stocks[worst]['tick_bps']:.0f}"
    held = later["stays"]["mean"] + later["away"]["mean"]
    busy = [touch["by_stock"][t]["paid"]["posted"]["mean"] for t in (worst, *spread)]
    settings = {
        "trees-500": "leaves of 500 orders",
        "trees-10000": "leaves of 10,000",
        "net-64": "a network twice as wide",
    }
    settings = {k: v for k, v in settings.items() if f"{k}/fifo - {k}/touch" in versus}
    judged = results.load("real_orders") or {}
    judge_says = judged.get("real", {}).get("fifo") if "own_price" in judged else None
    lines = [
        "# 10 · Which fills should a model learn from?",
        "",
        (
            f"*Generated by `python -m markout.learn.study` from {len(days)} NASDAQ ITCH sample days ({days[0]} to "
            f"{days[-1]}) and {len(tickers)} stocks, the data of reports 07 to 09.*"
        ),
        "",
        (
            "**Answer.** Not from touch fills. I trained the same models on the fills of four simulators and let each one "
            "decide which orders to post in the real queue, on days it had not seen. LightGBM trained on touch fills posts "
            f"{pct(touch['posted'])} of the orders. Its own backtest promises {bps(touch['promise'], interval=False)} bps per "
            f"possible order and the queue pays {bps(touch['queue'], interval=False)}. Trained on the queue it posts next to "
            "nothing, which is the right answer here: without a rebate, posting does not pay on average in these ten stocks, "
            f"not even for the 1% of the orders it likes best. The reason is that touch fills invent winners. "
            f"{pct(bad['only'], 0)} of the orders fill only under touch. For {pct(held, 0)} of those the price held or moved our "
            f"way, and a touch backtest books that as a gain. Most of the loss comes from one stock, {worst}; with a maker "
            f"rebate it spreads to {R.join(spread)}. Without order ids, the estimate from "
            "aggregated depth of report 09 leads to the same results as the real queue. The raw order flow adds nothing I "
            "can measure: a neural network that reads it decides no better than LightGBM on hand-made features."
        ),
        "",
        "## The question",
        "",
        "A model that decides when to post a passive order learns from examples, and someone has to say what each "
        "example was worth. For orders nobody sent, that someone is a fill simulator. Report 09 measured how often "
        "each simulator is wrong. This report asks what a model makes of those errors.",
        "",
        "## The setup",
        "",
        (
            f"- **Orders.** Those of reports 07 to 09: every {D.EVERY:.0f} s, 100 shares at the best bid and at the best ask, "
            f"resting for up to 60 s. That makes {meta['orders']:,} on {len(res['cells'])} stock-days. An order is worth its "
            f"filled share times what those shares gained {D.MARK:.0f} s after they were filled; if it never fills, 0."
        ),
        (
            "- **Four sources of fills.** Touch fills and the real queue, rebuilt from order ids, are the two I planned to "
            "compare. I added the two that people without order ids can use: trade-through fills and the estimate from "
            "aggregated depth (size and age rule of report 09). In the order touch, trade-through, estimate, queue, they fill "
            + R.join([pct(res["fills"][x]["all"]) for x in ("touch", "through", "l2", "fifo")])
            + " of the shares."
        ),
        (
            "- **The judge.** The real queue."
            + (
                f" Report 09 sent copies of real orders through it, and {pct(judge_says['exact'])} of the real fills came back "
                "with the right shares at the right moment. Most of those orders lived for a fraction of a second, so that "
                "test says less about orders that rest for a minute. It also says nothing about the rules for an order that "
                f"stays when the market moves past it, which bring {pct(1 - judged['own_price']['grid'], 0)} of the queue's "
                "shares; those are tested on a synthetic exchange only."
                if judge_says
                else ""
            )
        ),
        (
            f"- **Three models.** A table of averages by stock, imbalance and queue; LightGBM on {len(D.FEATURES)} hand-made "
            f"features; and a PyTorch network that reads the last {D.EVENTS} messages as they came, plus the same features. "
            "LightGBM and the network average three seeds. Every input is told from the side of the order, so buys and sells "
            "share one model."
        ),
        (
            "- **Days.** Five blocks of two neighbouring days. Each block is predicted by models that learned from seven of the "
            "other days, earlier and later ones; the eighth decides when training stops. A check below uses earlier days only. "
            "All settings were fixed beforehand on the 2012 sample of report 02."
        ),
        "- **Decision.** Post when the predicted value is above zero. Nothing is tuned to make that look good.",
        "",
        "## What each model does with its lesson",
        "",
        R.table(_rows(res, ("table", "trees", "net"), False)),
        "",
        (
            "Averages per possible order in bps, 0 when nothing is posted; every stock-day counts the same. Brackets are 95% "
            "intervals in which a day is one observation (Student's t, ten days). They speak for these ten stocks, not for "
            "others."
        ),
        "",
        (
            "The table, LightGBM and the network agree: a model that learned from touch fills expects a profit and takes a "
            f"loss. The queue-trained LightGBM simply does not post ({pct(queue['posted'], 2)} of the orders), so its advantage "
            f"of {bps(gap['all']['queue'], interval=False)} bps per possible order is the loss it avoids. Most of that is one stock. "
            f"{worst} trades at a few dollars, so its one-cent tick is worth {tick} bps and its lines are long: touch fills "
            f"complete {pct(stocks[worst]['fills']['touch'], 0)} of the shares, the queue "
            f"{pct(stocks[worst]['fills']['fifo'], 0)}, and the model posts "
            f"{pct(touch['by_stock'][worst]['posted'], 0)} of the orders. Without {worst} the advantage is "
            f"{bps(gap['rest']['queue'], 4)}: on most other stocks even touch fills lose money, so every model learns to stay "
            "out, or nearly so."
        ),
        "",
        "These are the comparisons I had written down before training, and the one with and without messages:",
        "",
        R.table(_planned(res)),
        "",
        "The last two columns let both models post the same share of the orders, their favourites first.",
        "",
        "## With a rebate",
        "",
        (
            f"Resting orders are usually paid a rebate. With {REBATE:g} cents a share, a common size, the wrong lesson costs "
            "money in more places:"
        ),
        "",
        R.table(_rows(res, ("trees", "net"), True)),
        "",
        mp.picture("k_promise", "By stock: what the touch backtest promised LightGBM and what the real queue paid"),
        "",
        R.table(
            [
                {
                    "stock": t,
                    "tick (bps)": f"{stocks[t]['tick_bps']:.2f}",
                    "shares filled, touch / queue": f"{pct(stocks[t]['fills']['touch'], 0)} / {pct(stocks[t]['fills']['fifo'], 0)}",
                    "posts, learned from touch": pct(touch["by_stock"][t]["paid"]["posted"]),
                    "its backtest says": bps(touch["by_stock"][t]["paid"]["promise"], interval=False),
                    "the queue pays": bps(touch["by_stock"][t]["paid"]["queue"]),
                    "posts, learned from the queue": pct(queue["by_stock"][t]["paid"]["posted"]),
                    "the queue pays it": bps(queue["by_stock"][t]["paid"]["queue"]),
                }
                for t in sorted(tickers, key=lambda t: -stocks[t]["tick_bps"])
            ]
        ),
        "",
        (
            f"LightGBM by stock, rebate included. On {R.join([worst, *spread])} the touch-trained model posts between "
            f"{pct(min(busy), 0)} and {pct(max(busy), 0)} of the orders and loses on them. The model that learned from the queue posts "
            f"{pct(queue['paid']['posted'])} of the orders and makes {bps(queue['paid']['queue'])}, which I cannot tell from zero."
        ),
        "",
        "## Two mistakes, and the one that matters",
        "",
        (
            f"Touch fills and the queue agree on most orders: {pct(bad['both'])} of them fill in both and "
            f"{pct(1 - bad['both']['mean'] - bad['only']['mean'])} in neither. The other {pct(bad['only'])} fill only under "
            "touch. There somebody traded at our price, but the line in front of us was longer than what they traded. When "
            f"those orders end, the best price still stands at our level in {pct(later['stays'], 0)} of the cases, has moved "
            f"away in our favour in {pct(later['away'], 0)}, and has gone past us in {pct(later['behind'], 0)}. A price that "
            "holds is worth half a spread to someone who bought at the bid, and touch fills book it. A real fill comes when the "
            "line is used up, and then the price often goes on through us."
        ),
        "",
        (
            f"So an invented fill earns {bps(per['invented'], 2)} bps and a real one {bps(per['real'], 2)}. That does not hang on "
            f"the {D.MARK:.0f} s: marked after {waits} s, the invented fills earn {then['invented']} bps and the real ones "
            f"{then['real']}."
        ),
        "",
        (
            f"The second mistake is about the orders that fill in both. Touch fills them whole, where the queue fills "
            f"{pct(later['in_part'], 0)} only in part, and {pct(later['early'], 0)} of them earlier. Most of these leads are too "
            f"short to matter: {pct(later['short']['mean'] / later['early']['mean'], 0)} are under 0.1 s. What counts is the "
            f"{pct(later['long_ahead'], 0)} that are more than {D.MARK:.0f} s ahead. Touch marks them while the mid is still on "
            f"our side of the order's price, and books {bps(later['long_told'], 2, False)} bps each. When the queue has really "
            f"filled them, the best price is past ours in {pct(later['long_past'], 0)} of the cases, and they earn "
            f"{bps(later['long_true'], 2, False)}."
        ),
        "",
        R.table(
            [
                {
                    "part of the gap between touch and queue": name,
                    "all stocks (bps per possible order)": bps(parts[k]["all"]),
                    f"without {worst}": bps(parts[k]["rest"]),
                }
                for k, name in (
                    ("invented", "fills that never happen"),
                    ("early", "real fills, marked at the wrong moment"),
                    ("long", f"  of which more than {D.MARK:.0f} s ahead"),
                    ("more", "shares the queue did not fill"),
                    ("always", "together"),
                )
            ]
        ),
        "",
        (
            "Which of them misleads the model? I trained LightGBM twice more, each time with only one of the two mistakes in its "
            "examples. This check was not planned; I added it after seeing the results above."
        ),
        "",
        R.table(
            [
                {
                    "mistakes in the examples": name,
                    "orders posted": pct(models[f"trees/{x}"]["posted"]),
                    "its own backtest says": bps(models[f"trees/{x}"]["promise"]),
                    "the real queue pays": bps(models[f"trees/{x}"]["queue"]),
                    "posted, with the rebate": pct(models[f"trees/{x}"]["paid"]["posted"]),
                    "the queue pays, with the rebate": bps(models[f"trees/{x}"]["paid"]["queue"]),
                }
                for x, name in MISTAKES.items()
            ]
        ),
        "",
        (
            "The invented fills do. With them alone the model still expects a profit and takes most of the loss. With the wrong "
            "moment and size alone it stays out, as it should. A rebate brings more orders close to break-even, and then the two "
            f"make each other worse: {bps(one['invented'], interval=False)} and {bps(one['early'], interval=False)} alone"
            + (", the second not clearly different from zero, " if one["early"]["hi"] > 0 else ", ")
            + f"but {bps(one['touch'], interval=False)} together."
        ),
        "",
        "## Is only the level wrong, or the ranking too?",
        "",
        (
            "A trader who has to post something cares about the order of the predictions, not their level. So let each model post "
            "the same share of orders, its favourites first:"
        ),
        "",
        mp.picture(
            "k_best", "Average result of the best orders by each model's own ranking, with and without one stock"
        ),
        "",
        (
            "Learning from touch fills costs some of the ranking as well. Queue-trained minus touch-trained LightGBM, per possible "
            f"order: {leads(gap, 'all')}. Without {worst}: {leads(gap, 'rest')}. Trade-through fills and the estimate from "
            "aggregated depth rank as well as the queue itself (at 10% the differences are "
            f"{bps(versus['trees/fifo - trees/through']['all']['top'][ten], 4)} and "
            f"{bps(versus['trees/fifo - trees/l2']['all']['top'][ten], 4)})."
        ),
        "",
        (
            "No model finds orders that pay on average: even the best 1% of the queue-trained LightGBM lose "
            f"{-each('trees/fifo', first):.2f} bps each before a rebate, and {-each('trees/fifo', first, 'top_rest'):.2f} without "
            f"{worst}."
        ),
        "",
        (
            "The chance of a fill shows the same bias. The touch-trained LightGBM expects "
            f"{pct(touch['says_filled'])} of the shares to fill, the queue-trained one {pct(queue['says_filled'])}; "
            f"{pct(res['fills']['fifo']['all'])} did. On {worst} it is {pct(touch['by_stock'][worst]['says_filled'], 0)} "
            f"against {pct(stocks[worst]['fills']['fifo'], 0)}."
        ),
        "",
        "## Does the raw order flow help?",
        "",
        (
            "Not enough to matter. The value of a single order is close to unpredictable for all of them. Against the plain "
            f"average of each stock, the queue-trained network explains {pct(net['r2_own'], 2)} of the variation on unseen days, "
            f"LightGBM {pct(queue['r2_own'], 2)}, and the network without the messages {pct(models['plain/fifo']['r2_own'], 2)}; "
            f"the touch-trained LightGBM does worse than the average ({pct(touch['r2_own'], 2)}). (Value in usual half-spreads, "
            f"cut at ±{CLIP:.0f}. Against one average for all stocks the numbers look better, {pct(net['r2'], 2)} and "
            f"{pct(queue['r2'], 2)}, but most of that is knowing which stock it is.)"
        ),
        "",
        (
            f"The network's decisions are no better either: it posts {pct(net['posted'])} of the orders, {pct(on_two, 0)} of them "
            f"on {R.join(two)}, and is paid {bps(net['queue'])} bps per possible order where LightGBM stays out. At the same "
            f"share posted (10%) the two differ by {bps(nets['all']['top'][ten], 4)}."
            + (
                f" With half of the orders posted the network picks slightly better ones, by {bps(nets['all']['top'][half], 4)}, "
                "but the messages are not the reason: with them it differs from the same network without them by "
                f"{bps(plain['all']['top'][ten], 4)} at 10% and {bps(plain['all']['top'][half], 4)} at 50%."
                if nets["all"]["top"][half]["lo"] > 0
                else f" The messages add {bps(plain['all']['top'][ten], 4)} to the network there."
            )
            + " Seven days of ten stocks are little for a network; the comparison may change with more."
        ),
        "",
        "## What to use",
        "",
        '- With order ids, label the examples in the rebuilt queue (`simulate(..., "fifo")`).',
        '- With aggregated depth only, use the size and age estimate (`match_cancels` with `simulate(..., "l2")`). It led to the '
        "same results as the real queue in every comparison above.",
        (
            f"- Trade-through fills give the same results here too. They fill fewer shares than the queue "
            f"({pct(res['fills']['through']['all'])} against {pct(res['fills']['fifo']['all'])}), and none of the invented "
            "winners are among them."
        ),
        "- Never touch fills, even if unseen days look good. The backtest on those days makes the same mistake and confirms it.",
        "",
        "## Checks",
        "",
        (
            f"- Seeds: with one seed at a time the advantage of the queue-trained LightGBM is {min(gap['seeds']):+.4f} to "
            f"{max(gap['seeds']):+.4f}."
        ),
        (
            f"- Leaving out one stock or one day at a time: {min(left):+.4f} to {max(left):+.4f} without the rebate, "
            f"{min(paid_left):+.4f} to {max(paid_left):+.4f} with it."
        ),
    ]
    if res["past"]:
        a, b = res["past"]["trees"], res["past"][PAST]
        lines.append(
            f"- Earlier days only. On the last {len(res['past']['days'])} days, models that learned from earlier days alone give "
            f"an advantage of {bps(b['queue'])}, and {bps(b['paid'])} with the rebate. The models above give "
            f"{bps(a['queue'])} and {bps(a['paid'])} on the same days."
        )
    if "trees/fifo-pulled - trees/touch-pulled" in versus:
        t, q = (models[f"trees/{x}"] for x in D.PULLED)
        v = versus["trees/fifo-pulled - trees/touch-pulled"]["all"]
        lines.append(
            "- Orders that get pulled. Above, an order waits out its 60 s even when the price leaves it. Traders pull, so I took "
            "every order back as soon as the best price on its side moved, in both simulators, and trained again. Touch fills then "
            f"promise {bps(t['promise'], interval=False)} and the queue pays {bps(t['queue'], interval=False)}; the queue-trained "
            f"model gets {bps(q['queue'], interval=False)}. The advantage is {bps(v['queue'])}, and {bps(v['paid'])} with the "
            "rebate."
        )
    if settings:
        lines.append(
            "- Other settings: "
            + ", ".join(
                f"{name} {bps(versus[f'{k}/fifo - {k}/touch']['all']['queue'])}" for k, name in settings.items()
            )
            + " (queue-trained minus touch-trained)."
        )
    lines += [
        "- Tests: replacing every message after the decision by nonsense changes no input; a planted signal is found and a "
        "shuffled one is not; the network turns the messages to the side of the order.",
        "",
        "## Limitations",
        "",
        "- Ten days and ten large US stocks, 100 shares, 60 s, no latency, and a markout to the mid after 10 s instead of a real "
        "exit.",
        "- Orders join the back of the queue at fixed times. A trader with a better place in line, or one who waits for the right "
        "moment to join, faces other odds.",
        "- The judge is a simulation as well. It counts a new order from the other side at our price as a trade with us. If "
        "all of those had been post-only, real fills would be fewer and worse ([report 07](07_many_days.md)).",
        "- One rebate for every stock. Real fee schedules depend on the exchange and on volume.",
        "- The models are small on purpose. A larger network with months of data may find more in the messages.",
        "",
        "## Earlier work",
        "",
        "- [Cheung et al. (2026)](https://arxiv.org/abs/2612.12087) train networks on labels from a strict queue and cut the cost "
        "of toxic fills by 0.21 bps on average, with a gain on 10 of 12 stocks. They do not compare with touch labels or with "
        "gradient boosting, which is what this report adds.",
        "- [Albers et al. (2025)](https://arxiv.org/abs/2502.18625) send real orders on Binance and find that the likely fills are "
        "the ones with worse returns.",
        "- [Lalor and Swishchuk (2024)](https://arxiv.org/abs/2409.12721) show that ignoring adverse fills inflates simulated "
        "market making.",
        "- Kolm, Turiel and Westray (2023, *Mathematical Finance* 33) find that order flow suits networks better than raw book "
        "states, which is why the network here reads messages.",
        "- Briola, Bartolucci and Aste (2025, *Quantitative Finance* 25) find that good forecasts of the book need not give trades "
        "that pay.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m markout.learn.study", description=__doc__.split("\n\n")[0])
    ap.add_argument("--prepare", action="store_true", help="build the inputs and labels of every stock-day")
    ap.add_argument("--train", choices=sorted(KINDS), help="fit one kind of model")
    ap.add_argument("--labels", help="the simulators to learn from, with commas (default: those the report needs)")
    ap.add_argument("--from-results", action="store_true", help=f"rewrite the report from results/{NAME}.json")
    ap.add_argument("--jobs", type=int, default=2, help="stock-days prepared at a time")
    a = ap.parse_args(argv)
    days = lobster.itch_days()
    if not days:
        raise SystemExit("no converted ITCH days: run `python -m markout.lob.itch <file>` first")
    if a.prepare:
        todo = [(t, d) for d in days for t in TICKERS if lobster.available((t,), d)]
        with ProcessPoolExecutor(a.jobs) as pool:
            for path in pool.map(D.prepare, todo):
                print(f"  {path.name}", flush=True)
        return 0
    if a.train:
        train(a.train, tuple(a.labels.split(",")) if a.labels else LESSONS.get(a.train, PLANNED), days)
        return 0
    if a.from_results:
        res = results.load(NAME)
        if res is None:
            raise SystemExit("no saved results: train the models first")
    else:
        with ProcessPoolExecutor(a.jobs) as pool:
            later = list(pool.map(mistakes_later, [(d, t) for _, t, d in keys(days)]))
        res = summarize(collect(days), later)
    needed = [f"trees/{x}" for x in (*D.LABELS, *D.MIXED)] + ["net/touch", "net/fifo"]
    missing = [m for m in needed if m not in res["models"]]
    if missing:
        raise SystemExit(f"no predictions yet for {', '.join(missing)}: run --train first")
    figures(res)
    results.save(NAME, res)
    R.write("10_labels", write(res))
    print("wrote reports/10_labels.md")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
