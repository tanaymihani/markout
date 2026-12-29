"""Robustness checks that are not in report 02.

Post-or-cross, gross of fees: (a) horizon H = 10, 30, 60 s (the posted order lives H seconds;
both actions are marked to the mid at t + H); (b) queue buckets scaled by the morning-only
median queue instead of the full-day median. Fills: (c) the markouts if every order that came
to rest against ours had been post-only. Writes reports/results/fill_robustness.json.
Needs the LOBSTER sample files (`make lobster`); run from the repository root.
"""

import json
from dataclasses import asdict

import numpy as np

from markout.lob.lobster import SPLIT, TICKERS, load_day
from markout.lob.markouts import order_markouts, queue_buckets, sample_orders, summarize_markouts
from markout.lob.multiday import BOUND_MODELS, if_post_only
from markout.lob.postcross import block_bootstrap_ci, decisions, evaluate_rule
from markout.paths import RESULTS

OUT = RESULTS / "fill_robustness.json"
SEEDS = {"touch": 0, "fifo": 1}


def summary(d, model, horizon):
    r = asdict(evaluate_rule(d, model, horizon=horizon, seed=SEEDS[model]))
    test = d[(d["model"] == model) & (d["t"] >= SPLIT)]
    r["always_post_ci"] = block_bootstrap_ci(test["t"].to_numpy(), test["ev_post"].to_numpy(), seed=SEEDS[model])
    return r


rows = []
for ticker in TICKERS:
    day = load_day(ticker)
    for horizon in (10.0, 30.0, 60.0):
        pc = decisions(day, horizon=horizon)
        for model in SEEDS:
            rows.append({"ticker": ticker, "check": "horizon", "horizon": horizon, **summary(pc, model, horizon)})
        if horizon == 30.0:
            d = pc.copy()
            morning = d[(d["model"] == "fifo") & (d["t"] + horizon <= SPLIT)]["queue"].to_numpy()
            d["queue_bucket"] = queue_buckets(d["queue"].to_numpy(), float(np.median(morning)))
            for model in SEEDS:
                rows.append(
                    {"ticker": ticker, "check": "morning_median", "horizon": horizon, **summary(d, model, horizon)}
                )
    sample = sample_orders(day)
    bound = if_post_only(day, sample, "auto")
    for r in summarize_markouts(order_markouts(day, sample, models=BOUND_MODELS)):
        m = r["model"]
        d_fill, d_mk = 100 * (bound["p_fill"][m] - r["p_fill"]), bound["mk10_bps"][m] - r["mk_10_bps"]
        rows.append(
            {"ticker": ticker, "check": "post_only", "horizon": 10.0, "model": m, "dp_fill_pp": d_fill, "dmk_bps": d_mk}
        )
    print(ticker, "done")
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(rows, indent=1))
print("wrote", OUT)
