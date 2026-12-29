"""Build the paper's tables and figure on the whole exchange (Experiment C) from saved results.

Inputs:  reports/results/whole_exchange.json        (written by `python -m markout.lob.exchange`)
         reports/results/whole_exchange_stocks.csv  (the same run, one row per security)
Outputs: <out>/generated/tab_exchange.tex, tab_correction.tex, <out>/figures/fig_exchange.pdf (+ a PNG preview)

Run from the repository root:  .venv/bin/python paper/scripts/exchange_assets.py [--out paper]
"""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from markout import results  # noqa: E402
from markout.paths import RESULTS  # noqa: E402

# the look of make_assets.py: same colors for the same fill models, line style and marker repeat them for print
TOUCH, FIFO = "#2a78d6", "#eb6834"
INK, INK2, GRID, BASE = "#0b0b0b", "#52514e", "#e1e0d9", "#9a998f"
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7.5,
    "axes.edgecolor": BASE,
    "axes.linewidth": 0.6,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
}


def signed(x: float, d: int = 2) -> str:
    return f"{x:+.{d}f}".replace("-", "$-$").replace("+", "$+$")


def by_queue(gap: dict, stocks: list[dict]) -> str:
    """The gap in groups of securities by the length of the queue, and over all of them."""
    q, middle = gap["quantiles"], gap["quantiles"]["q"].index(0.5)
    filled = [100 * statistics.median(float(s[f"filled_{m}"]) for s in stocks) for m in ("touch", "queue")]
    rows = []
    for g in gap["by_queue"]:
        name = f"{g['from']} to {g['to']}" if g["to"] else f"{g['from']} and more"
        fills = [100 * g["p_fill"][m] for m in ("touch", "fifo")]
        rows.append(
            (name, g["stocks"], g["half"], *fills, g["touch"], g["fifo"], g["gap_bps"], *g["gap"], g["gap_companies"])
        )
    total = (q["half"][middle], *filled, q["touch"][middle], q["fifo"][middle], q["gap_bps"][middle])
    rows.append(("All", gap["stocks"], *total, *q["gap"][middle - 1 : middle + 2], gap["by_kind"]["companies"]["gap"]))
    body = [
        f"{name} & {n:,} & {half:.2f} & {a:.0f} & {b:.0f} & {signed(t)} & {signed(f)} & {bps:.2f} & {mid:.2f} & "
        f"{lo:.2f}--{hi:.2f} & {firms:.2f} \\\\"
        for name, n, half, a, b, t, f, bps, lo, mid, hi, firms in rows
    ]
    head = r"""\begin{tabular}{lrrrrrrrrcr}
\toprule
 & & Half- & \multicolumn{2}{c}{Filled (\%)} & \multicolumn{2}{c}{Markout (bps)} & \multicolumn{4}{c}{Touch gap} \\
\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-11}
 & Secu- & spread & & & & & & Half- & Middle & Company \\
Queue & rities & (bps) & Touch & FIFO & Touch & FIFO & Bps & spreads & half & shares \\
\midrule"""
    return "\n".join([head, *body[:-1], r"\midrule", body[-1], r"\bottomrule", r"\end{tabular}"]) + "\n"


def estimates(fix: dict) -> str:
    """How far each estimate of the FIFO markout is off, on the half that was held out."""
    names = {
        "touch": "Touch fills, unadjusted",
        "a guess of 0.3": "Touch fills minus 0.3 half-spreads",
        "flat": f"Touch fills minus a fitted constant ({fix['coefficients']['flat'][0]:.2f} half-spreads)",
        fix["best_form"]: r"Linear correction, equation~(\ref{eq:correction})",
        "l2": "Queue estimated from aggregated depth",
    }
    rows = [
        f"{name} & {e['median_half_spreads']:.3f} & {e['median_bps']:.2f} & {signed(e['bias_bps'])} & "
        f"{100 * e['false_profits_caught']:.0f} \\\\"
        for name, e in ((names[k], fix["test"][k]) for k in names)
    ]
    head = r"""\begin{tabular}{lrrrr}
\toprule
 & \multicolumn{2}{c}{Median absolute error} & Median & False gains \\
\cmidrule(lr){2-3}
Estimate of the FIFO markout & Half-spreads & Bps & bias (bps) & identified (\%) \\
\midrule"""
    return "\n".join([head, *rows, r"\bottomrule", r"\end{tabular}"]) + "\n"


def figure(gap: dict) -> plt.Figure:
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(6.5, 2.7), layout="constrained", gridspec_kw={"width_ratios": [1.2, 1]}
    )
    p = gap["points"]
    for etp, color, name in ((0, "#8fa9c4", "Company shares"), (1, "#1baf7a", "Exchange-traded products")):
        x, y = ([v for v, e in zip(p[k], p["etp"]) if e == etp] for k in ("queue_trades", "gap"))
        left.plot(x, y, "o", color=color, markersize=1.7, markeredgewidth=0, alpha=0.75, label=name)
    centers = [(max(g["from"], 0.5) * (g["to"] or 64)) ** 0.5 for g in gap["by_queue"]]
    left.plot(
        centers, [g["gap"][1] for g in gap["by_queue"]], "-D", color=INK, linewidth=1.1, markersize=3.4, label="Median"
    )
    left.set_xscale("log", base=2)
    left.set_xticks([0.5, 1, 2, 4, 8, 16, 32, 64, 128], ["0.5", "1", "2", "4", "8", "16", "32", "64", "128"])
    left.set_ylim(0, 1.2)
    left.set_title("Touch gap of each security", loc="left")
    left.set_xlabel("Length of the queue (average trades)")
    left.set_ylabel("Touch minus FIFO (half-spreads)")
    left.legend(loc="upper left", frameon=False, handletextpad=0.4, markerscale=1.6)

    pays = gap["pays"]
    for model, color, style, name in (("touch", TOUCH, "-", "Touch fills"), ("fifo", FIFO, "--", "FIFO fills")):
        right.plot(pays["rebate_cents"], pays[model], style, color=color, linewidth=1.4, label=name)
        k = pays["rebate_cents"].index(0.2)
        right.plot([0.2], [pays[model][k]], "o" if model == "touch" else "s", color=color, markersize=4)
        right.annotate(f"{pays[model][k]}", (0.2, pays[model][k]), (-4, 5), textcoords="offset points", ha="right")
    right.set_xlim(0, 0.35)
    right.set_ylim(-12, None)
    right.set_title("Securities with a profitable average fill", loc="left")
    right.set_xlabel("Maker rebate (cents per share)")
    right.set_ylabel("Number of securities")
    right.legend(loc="upper left", frameon=False, handlelength=2.6)
    return fig


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1], help="the folder of the paper")
    out = a.parse_args().out
    res = results.load("whole_exchange")
    with open(RESULTS / "whole_exchange_stocks.csv", newline="") as f:
        stocks = list(csv.DictReader(f))
    for d in ("generated", "figures"):
        (out / d).mkdir(parents=True, exist_ok=True)
    (out / "generated/tab_exchange.tex").write_text(by_queue(res["gap"], stocks))
    (out / "generated/tab_correction.tex").write_text(estimates(res["correction"]))
    plt.rcParams.update(STYLE)
    fig = figure(res["gap"])
    fig.savefig(out / "figures/fig_exchange.pdf")
    fig.savefig(out / "generated/fig_exchange_preview.png", dpi=220)
    print(
        "wrote",
        *(out / p for p in ("generated/tab_exchange.tex", "generated/tab_correction.tex", "figures/fig_exchange.pdf")),
    )


if __name__ == "__main__":
    main()
