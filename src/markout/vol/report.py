"""Report 06: `python -m markout.vol.report` (reads the saved index data; never refetches)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from markout import plotting as mp
from markout import reporting as R
from markout import results
from markout.vol import data, vrp
from markout.vol import straddle as ST
from markout.vol import strategy as S

COMMON = "2006-08-01"  # VIX3M starts in July 2006: every rule is compared on the same months
LONG = "1993-01-01"  # the HAR forecast needs three years of history first
COSTS = (0.0, 0.5, 1.0)  # vol points of strike paid per trade
SHIFTS = (0.0, -1.0, -2.0, -3.0)  # vol points below VIX at which the straddle is priced


def kelly_after_2008(pnl: pd.Series) -> dict:
    """Kelly sizes fitted on 1993-2007 outcomes, then lived through 2008 onward."""
    pre, after = pnl.loc[:"2007-12-31"].to_numpy(), pnl.loc["2008-01-01":]
    post = after.to_numpy()
    k_pre = S.kelly_exact(pre)
    sims = []
    for label, v in [
        ("continuous mu/sigma^2", k_pre["v_continuous"]),
        ("full Kelly", k_pre["v_star"]),
        ("half Kelly", 0.5 * k_pre["v_star"]),
        ("quarter Kelly", 0.25 * k_pre["v_star"]),
    ]:
        w = S.wealth_path(post, v)
        busted = bool((1 + v * post).min() <= 0)
        sims.append(
            {
                "sizing": label,
                "vega_per_100": 100 * v,
                "final_wealth": 0.0 if busted else float(w[-1]),
                "max_drawdown": -1.0 if busted else S.max_drawdown(w),
                "busted": busted,
            }
        )
    v_survive = 0.999 / -post.min()
    return {
        "kelly_pre2008": k_pre,
        "kelly_after_2008": sims,
        "post2008_worst": {"date": day(after.idxmin()), "pnl": float(post.min())},
        "survivable_vega_per_100": 100 * v_survive,
        "survivable_share_of_pre2008_kelly": v_survive / k_pre["v_star"],
    }


def day(t) -> str:
    """A roll date as 2008-10-01, a calendar month as 2008-10."""
    return str(t.date()) if isinstance(t, pd.Timestamp) else str(t)


def calendars(days: pd.DataFrame) -> list[pd.Series]:
    """The H monthly calendars inside a ladder: calendar k sells on trading days k, k + H, k + 2H, ..."""
    return [days.iloc[k :: S.H].sum(axis=1) for k in range(S.H)]


def spread(values) -> dict:
    v = np.asarray(values, float)
    return {"lo": float(v.min()), "median": float(np.median(v)), "hi": float(v.max())}


def atm_gap(fr: pd.DataFrame) -> dict | None:
    """VIX minus the ~30-day ATM implied vol on the SPY chain saved for report 04 (one day)."""
    snap = (results.load("options") or {}).get("snapshot") or {}
    if not snap.get("available"):
        return None
    e = min(snap["expiries"], key=lambda e: abs(e["days"] - 30))
    day = pd.Timestamp(snap["meta"]["quote_time_et"][:10])
    if day not in fr.index:
        return None
    vix = float(fr.loc[day, "vix"])
    return {
        "date": str(day.date()),
        "days": int(e["days"]),
        "atm_iv": 100 * e["smile_atm_iv"],
        "vix": vix,
        "gap": vix - 100 * e["smile_atm_iv"],
    }


def straddle_analysis(fr: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """The same premium collected with a delta-hedged ATM straddle: same closes, same implied
    vol, same 0.5 vol point cost, plus 1 bp per unit of index traded for the hedge."""
    each, st_days = ST.every_close(fr, LONG)
    sw_days, _ = S.swap_days(fr, S.RULES[0], LONG)
    days = {"var_swap": sw_days, "straddle": st_days}
    months = pd.DataFrame({k: S.ladder(d, fr.index) for k, d in days.items()})
    single = {k: calendars(d) for k, d in days.items()}
    inst = {}
    for col in days:
        by_day = [kelly_after_2008(c) for c in single[col]]
        fits = [S.kelly_exact(c.to_numpy()) for c in single[col]]
        inst[col] = {
            **S.stats(months[col]),
            "kelly": S.kelly_exact(months[col].to_numpy()),
            **kelly_after_2008(months[col]),
            "calendars": {
                "sharpe_ann": spread([S.stats(c)["sharpe_ann"] for c in single[col]]),
                "worst_pnl": spread([c.min() for c in single[col]]),
                "continuous_over_exact": spread([f["v_continuous"] / f["v_star"] for f in fits]),
                "continuous_over_ruin": spread([f["v_continuous"] / f["v_max"] for f in fits]),
                "busted": {
                    b["sizing"]: sum(r["kelly_after_2008"][i]["busted"] for r in by_day)
                    for i, b in enumerate(by_day[0]["kelly_after_2008"])
                },
                "best_quarter_drawdown": max(r["kelly_after_2008"][3]["max_drawdown"] for r in by_day),
            },
        }
    g, attr = each["gross"], each["attribution"]

    def month(d, r) -> dict:
        return {
            "date": str(d.date()),
            "vix": float(r.vix),
            "realized": float(r.rv_vol),
            "eff_vol": float(r.eff_vol),
            "exposure": float(r.exposure),
            "var_swap": float(r.var_swap),
            "straddle": float(r.straddle),
        }

    worst: list[dict] = []  # the five worst sale dates that do not share a day with a worse one
    at = pd.Series(np.arange(len(each)), index=each.index)
    for d, r in each.sort_values("var_swap").iterrows():
        if all(abs(at[d] - at[pd.Timestamp(w["date"])]) >= S.H for w in worst):
            worst.append(month(d, r))
        if len(worst) == 5:
            break
    worse = each[each["straddle"] < each["var_swap"]]  # sale dates on which the straddle did worse
    rel = worse["straddle"].idxmin() if len(worse) else None
    sim = ((results.load("options") or {}).get("hedging") or {}).get("attribution") or []
    shifts = []
    for sh in SHIFTS:
        dd = st_days if sh == 0 else ST.every_close(fr, LONG, vol_shift=sh)[1]
        m = S.ladder(dd, fr.index)
        st = S.stats(m)
        shifts.append(
            {
                "shift": sh,
                "sharpe_ann": st["sharpe_ann"],
                "mean_pnl": st["mean_pnl"],
                "worst_pnl": st["worst_pnl"],
                "v_star": S.kelly_exact(m.to_numpy())["v_star"],
                "calendars_below_swap": sum(
                    S.stats(a)["sharpe_ann"] < S.stats(b)["sharpe_ann"]
                    for a, b in zip(calendars(dd), single["var_swap"])
                ),
            }
        )
    ratio = [a.min() / b.min() for a, b in zip(single["straddle"], single["var_swap"])]
    out = {
        "period": [day(months.index.min()), day(months.index.max())],
        "months": int(len(months)),
        "closes": int(len(each)),
        "instruments": inst,
        "corr": float(np.corrcoef(months["var_swap"], months["straddle"])[0, 1]),
        "attribution_r2": float(1 - np.var(g - attr) / np.var(g)),
        "sim_daily_attribution_r2": next((a["attr_r2"] for a in sim if a["label"] == "1 day"), None),
        "mean_hedge_cost": float(each["hedge_cost"].mean()),
        "worst_ratio_calendars": spread(ratio),
        "worst": worst,
        "straddle_worse": month(rel, each.loc[rel]) if rel is not None else None,
        "share_straddle_worse_in_losses": float((worse["var_swap"] < 0).sum() / (each["var_swap"] < 0).sum()),
        "shifts": shifts,
        "atm_gap": atm_gap(fr),
    }
    return out, months


def interval_coverage(months: pd.DataFrame, rule: str, reps: int = 300, n_boot: int = 500) -> dict:
    """How often the 95% intervals would cover the truth if these months were the whole truth: draw
    new histories of the same length from them, build the intervals, count."""
    from markout.evaluation.bootstrap import sharpe_ci, sharpe_diff_ci
    from markout.evaluation.dsr import sharpe

    x = months[[rule, "always"]].to_numpy()
    truth = sharpe(x[:, 0]) - sharpe(x[:, 1]), sharpe(x[:, 1])
    rng = np.random.default_rng(0)
    hits = np.zeros(2)
    for i in range(reps):
        y = x[rng.integers(0, len(x), len(x))]
        gain = sharpe_diff_ci(y[:, 0], y[:, 1], n_boot=n_boot, block=1.0, seed=i)
        own = sharpe_ci(y[:, 1], n_boot=n_boot, block=1.0, seed=i)
        hits += [gain["lo"] <= truth[0] <= gain["hi"], own["lo"] <= truth[1] <= own["hi"]]
    return {"reps": reps, "gain": float(hits[0] / reps), "sharpe": float(hits[1] / reps)}


def analyse(fr: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.Series]:
    from markout.evaluation.bootstrap import sharpe_ci, sharpe_diff_ci
    from markout.evaluation.dsr import deflated_sharpe

    A = np.sqrt(S.ROLLS_PER_YEAR)
    valid = fr.dropna(subset=["rv"])
    prem = valid["vix"] - valid["rv_vol"]
    out = {
        "period": [str(valid.index.min().date()), str(valid.index.max().date())],
        "days": int(len(valid)),
        "mean_premium_vol": float(prem.mean()),
        "median_premium_vol": float(prem.median()),
        "share_implied_above": float((prem > 0).mean()),
        "corr_vix_rv": float(np.corrcoef(valid["vix"], valid["rv_vol"])[0, 1]),
    }
    sold = {r.name: S.swap_days(fr, r, COMMON) for r in S.RULES}
    months = pd.DataFrame({k: S.ladder(d, fr.index) for k, (d, _) in sold.items()})
    single = {k: calendars(d) for k, (d, _) in sold.items()}
    by_day = pd.DataFrame({k: [S.stats(c)["sharpe_ann"] for c in cs] for k, cs in single.items()})
    rows = []
    for name, (_, traded) in sold.items():
        ci = sharpe_ci(months[name].to_numpy(), level=0.95, n_boot=5000, seed=0)
        gain = None
        if name != "always":
            g = sharpe_diff_ci(months[name].to_numpy(), months["always"].to_numpy(), level=0.95, n_boot=5000, seed=0)
            gain = {k: A * g[k] for k in ("point", "lo", "hi")}
        rows.append(
            {
                "rule": name,
                **S.stats(months[name]),
                "share_traded": float(traded.mean()),
                "sharpe_lo": ci["lo"] * A,
                "sharpe_hi": ci["hi"] * A,
                "gain": gain,
                "calendars": {
                    **spread(by_day[name]),
                    "above_always": int((by_day[name] > by_day["always"]).sum()),
                    "smaller_drawdown": sum(
                        S.stats(c)["max_drawdown"] > S.stats(b)["max_drawdown"]
                        for c, b in zip(single[name], single["always"])
                    ),
                    "worst_pnl": spread([c.min() for c in single[name]]),
                },
            }
        )
    out["closes"] = int(len(sold["always"][1]))
    out["rules"] = rows

    def deflate(pnl: pd.DataFrame) -> tuple[str, dict]:
        srs = (pnl.mean() / pnl.std(ddof=1)).fillna(0.0)
        name = str(srs.idxmax())
        return name, deflated_sharpe(pnl[name].to_numpy(), trial_srs=srs.to_numpy(), n_trials=len(srs))

    best_rule, out["dsr"] = deflate(months)
    out["best_rule"] = best_rule
    # what one calendar would have reported, for each of the H days it could have started on
    picks = [deflate(pd.DataFrame({name: cs[k].to_numpy() for name, cs in single.items()})) for k in range(S.H)]
    first, best0 = by_day.iloc[0], picks[0][0]
    worst0 = [c.min() for c in single["always"]]
    out["one_calendar"] = {
        "sharpe": by_day.to_dict("list"),
        "first_day": str(sold["always"][0].index[0].date()),
        "first": {k: float(v) for k, v in first.items()},
        "first_best": best0,
        "first_dsr": float(picks[0][1]["dsr"]),
        "first_rank": int((by_day[best0] > first[best0]).sum()) + 1,
        "first_best_range": spread(by_day[best0]),
        "first_worst": float(worst0[0]),
        "first_worst_rank": int(np.sum(np.array(worst0) > worst0[0])) + 1,
        "worst_range": spread(worst0),
        "best_rule_counts": pd.Series([p[0] for p in picks]).value_counts().to_dict(),
        "dsr_above_95": sum(p[1]["dsr"] >= 0.95 for p in picks),
        "calendars": S.H,
    }
    out["coverage"] = interval_coverage(months, best_rule)
    shown = [
        "always",
        "contango",
        out["best_rule"] if out["best_rule"] not in ("always", "contango") else "har + contango",
    ]
    out["shown"] = shown
    out["costs"] = [
        {
            "cost_vol": c,
            **{
                r.name: S.stats(S.ladder(S.swap_days(fr, r, COMMON, cost_vol=c)[0], fr.index))["sharpe_ann"]
                for r in S.RULES
                if r.name in shown
            },
        }
        for c in COSTS
    ]
    # by calendar month: VIX at the last close before it, the index's realized vol within it
    r2 = fr["r"] ** 2
    m = fr.index.to_period("M")
    realized = 100 * np.sqrt(252 * r2.groupby(m).mean())
    before = fr["vix"].groupby(m).last().shift(1)
    out["worst_months"] = [
        {
            "month": str(t),
            "vix": float(before[t]),
            "realized": float(realized[t]),
            **{k: float(months.loc[t, k]) for k in shown},
        }
        for t in months["always"].nsmallest(5).index
    ]
    # sizing: exact Kelly on the long history, then the same rule under estimation error
    long_months = S.ladder(S.swap_days(fr, S.RULES[0], LONG)[0], fr.index)
    out["kelly_full"] = S.kelly_exact(long_months.to_numpy())
    out.update(kelly_after_2008(long_months))
    out["long_period"] = [day(long_months.index.min()), day(long_months.index.max())]
    return out, months, by_day, long_months


def figures(
    fr: pd.DataFrame, a: dict, months: pd.DataFrame, by_day: pd.DataFrame, long_months: pd.Series, both: pd.DataFrame
) -> None:
    m = fr.dropna(subset=["rv"]).resample("ME").last()

    def vix_rv():
        fig, ax = mp.subplots(h=3.4)
        ax.plot(m.index, m["vix"], color=mp.series(0), label="VIX (implied, next 30 days)")
        ax.plot(m.index, m["rv_vol"], color=mp.series(1), label="S&P 500 realized vol, next 21 days")
        ax.set_ylabel("annualized vol, points")
        mp.legend(ax, loc="upper left")
        mp.title(ax, "Implied volatility usually overstates what follows", "Month-end values, 1990 onward")
        return fig

    mp.render("h_vix_vs_realized", vix_rv)

    def hist():
        fig, ax = mp.subplots(w=6.4, h=3.4)
        ax.hist(months["always"], bins=60, color=mp.series(0), edgecolor=mp.surface(), linewidth=0.6)
        ax.axvline(0, color=mp.baseline_color(), linewidth=0.9)
        ax.set_xlabel(r"PnL per \$1 of vega, one calendar month")
        ax.set_ylabel("months")
        mp.title(ax, "Small gains, rare large losses", f"Selling variance at every close since {COMMON[:4]}")
        return fig

    mp.render("h_pnl_hist", hist)

    def cum():
        fig, ax = mp.subplots(h=3.6)
        for i, name in enumerate(a["shown"]):
            ax.plot(months.index.to_timestamp(how="end"), months[name].cumsum(), color=mp.series(i), label=name)
        mp.zero_line(ax)
        ax.set_ylabel(r"cumulative PnL per \$1 of vega")
        mp.legend(ax, loc="upper left")
        mp.title(
            ax,
            "Selling one month of S&P variance, a little at every close",
            "0.5 vol point cost per trade; rules use only what is known at each close",
        )
        return fig

    mp.render("h_cumulative", cum)

    def start_days():
        fig, ax = mp.subplots(h=3.5)
        names = list(by_day.columns)
        ladder = {r["rule"]: r["sharpe_ann"] for r in a["rules"]}
        for i, name in enumerate(names):
            y = len(names) - 1 - i
            ax.scatter(
                by_day[name],
                np.full(len(by_day), y),
                s=38,
                color=mp.series(0),
                alpha=0.5,
                linewidths=0,
                label="one of the 21 possible calendars" if i == 0 else None,
            )
            ax.scatter(
                [by_day[name].iloc[0]],
                [y],
                s=62,
                facecolors="none",
                edgecolors=mp.ink(),
                linewidths=1.3,
                zorder=3,
                label=f"the one starting {a['one_calendar']['first_day']}" if i == 0 else None,
            )
            ax.scatter(
                [ladder[name]],
                [y],
                s=62,
                marker="D",
                color=mp.series(1),
                edgecolors=mp.surface(),
                linewidths=1.2,
                zorder=4,
                label="all 21 at once (the ladder)" if i == 0 else None,
            )
        ax.axvline(0, color=mp.baseline_color(), linewidth=0.9)
        ax.set_yticks(range(len(names)), names[::-1])
        ax.set_ylim(-0.6, len(names) + 0.1)
        ax.grid(False, axis="y")
        ax.grid(True, axis="x")
        ax.set_xlabel("annualized Sharpe")
        mp.legend(
            ax,
            loc="upper right",
            ncol=3,
            columnspacing=1.2,
            handletextpad=0.3,
            frameon=True,
            facecolor=mp.surface(),
            edgecolor="none",
            framealpha=1.0,
        )
        mp.title(ax, "The same rule, a different first day", "Every dot is the same strategy on the same data")
        return fig

    mp.render("h_start_days", start_days)

    after = long_months.loc["2008-01":]

    def kelly():
        fig, ax = mp.subplots(h=3.6)
        for i, s in enumerate(a["kelly_after_2008"][1:]):
            v = s["vega_per_100"] / 100
            w = S.wealth_path(after.to_numpy(), v)
            ax.plot(
                after.index.to_timestamp(how="end"),
                np.maximum(w, 1e-3),
                color=mp.series(i),
                label=f"{s['sizing']} ({s['vega_per_100']:.2f})",
            )
        ax.set_yscale("log")
        ax.set_ylabel("wealth (start = 1, log scale)")
        ax.set_ylim(5e-4, None)
        ax.annotate(
            "wiped out",
            xy=(0.99, 0.02),
            xycoords="axes fraction",
            ha="right",
            va="bottom",
            fontsize=8.5,
            color=mp.ink("secondary"),
        )
        mp.legend(
            ax,
            loc="center",
            bbox_to_anchor=(0.41, 0.33),
            title=r"sizing fitted on 1993–2007 (\$ vega per \$100)",
            title_fontsize=8.5,
        )
        mp.title(ax, "Kelly sizing chosen before 2008, lived through it", "Always-sell rule, 0.5 vol point cost")
        return fig

    mp.render("h_kelly", kelly)

    def straddle():
        fig, ax = mp.subplots(w=6.4, h=4.6)
        x, y = both["var_swap"], both["straddle"]
        lo, hi = min(x.min(), y.min()) - 4, max(x.max(), y.max()) + 4
        ax.plot([lo, hi], [lo, hi], color=mp.ink("muted"), linewidth=1.0, linestyle="--", label="same PnL")
        ax.scatter(x, y, s=14, color=mp.series(0), alpha=0.65, linewidths=0, label="one calendar month")
        for t in both.nsmallest(5, "var_swap").index:
            ax.annotate(
                str(t),
                xy=(both.loc[t, "var_swap"], both.loc[t, "straddle"]),
                xytext=(7, 0),
                textcoords="offset points",
                va="center",
                fontsize=8.5,
                color=mp.ink("secondary"),
            )
        ax.set_xlim(lo, hi)
        ax.set_ylim(min(y.min(), -40) - 4, y.max() + 6)
        ax.set_xlabel(r"short variance swaps: PnL per \$1 of vega")
        ax.set_ylabel("short straddles, delta-hedged daily")
        mp.legend(ax, loc="lower right")
        mp.title(
            ax,
            "Same closes, same implied vol: the straddle's crashes are milder",
            f"{both.index.min().year}–{both.index.max().year}, both sold at every close at VIX, 0.5 vol point cost",
        )
        return fig

    mp.render("h_straddle", straddle)


def straddle_section(sd: dict) -> list[str]:
    n = R.num
    vs, st = sd["instruments"]["var_swap"], sd["instruments"]["straddle"]
    w0, sw, gap = sd["worst"][0], sd["straddle_worse"], sd["atm_gap"]
    rows = [
        {
            "instrument": label,
            "Sharpe": s["sharpe_ann"],
            "skew": s["skew"],
            "worst month": s["worst_pnl"],
            "worst 5% (mean)": s["cvar5"],
            "max drawdown": s["max_drawdown"],
            "Kelly": 100 * s["kelly"]["v_star"],
            "ruin at": 100 * s["kelly"]["v_max"],
            "mu/sigma^2": 100 * s["kelly"]["v_continuous"],
        }
        for label, s in (("short variance swaps", vs), ("short straddles, delta-hedged", st))
    ]
    alive = [s for s in st["kelly_after_2008"][1:] if not s["busted"]]  # full, half, quarter
    bust = st["calendars"]["busted"]
    single = (
        f" On the {S.H} single calendars, half Kelly is wiped out on {bust['half Kelly']} and a quarter on "
        f"{bust['quarter Kelly']}."
    )
    if alive:
        busted = [s["sizing"] for s in st["kelly_after_2008"][1:] if s["busted"]]
        survival = (
            f"Fitted on 1993–2007 alone, the straddle's {alive[0]['sizing']} lives through 2008 onward, with a "
            f"{-100 * alive[0]['max_drawdown']:.0f}% drawdown on the way"
            + (f"; {' and '.join(busted)} are wiped out." if busted else ".")
            + single
        )
    else:
        survival = (
            "Fitted on 1993–2007 alone, every fraction down to a quarter Kelly is still wiped out after 2008, "
            "for the straddle as for the variance swap." + single
        )
    if w0["eff_vol"] < w0["realized"]:
        why = f"because the big days came after the index had left the strike (gamma-weighted vol {n(w0['eff_vol'])})"
    else:
        why = f"even though its gamma-weighted vol was {n(w0['eff_vol'])}"
    worse = ""
    if sw and sw["straddle"] < 0:
        worse = (
            f" The straddle is not always the safer side. Of the closes on which the swap went on to lose money, the "
            f"straddle lost more on {n(100 * sd['share_straddle_worse_in_losses'])}%. The worst was {sw['date']}, when "
            f"the index stayed near enough to the strike to keep {sw['exposure']:.2f} times the average gamma: it lost "
            f"{n(-sw['straddle'])} against the swap's {n(-sw['var_swap'])}."
        )
    sim = sd["sim_daily_attribution_r2"]
    attribution = (
        f"On these real paths the gamma–theta attribution explains {n(100 * sd['attribution_r2'])}% of the "
        "variance of the straddle's PnL"
        + (f", against {n(100 * sim)}% for the same daily hedge on the lognormal paths of report 04." if sim else ".")
    )
    below = next((s for s in sd["shifts"] if s["sharpe_ann"] < vs["sharpe_ann"]), None)
    above = [s for s in sd["shifts"] if s["sharpe_ann"] >= vs["sharpe_ann"]][-1]
    price = (
        "The catch is the price. VIX averages the whole smile, including the expensive downside puts, so an "
        "at-the-money straddle trades below it"
        + (
            f": on the SPY chain saved for report 04 ({gap['date']}), {gap['days']}-day at-the-money implied vol "
            f"was {n(gap['atm_iv'])}% against a VIX close of {n(gap['vix'])}, {n(gap['gap'])} points lower."
            if gap
            else "."
        )
        + " Pricing the straddle below VIX leaves its tail about where it was and takes the premium away:"
    )
    between = gap and below and -above["shift"] <= gap["gap"] <= -below["shift"]
    after = (
        f"At a {-above['shift']:g}-point discount the straddle still has the higher Sharpe ({n(above['sharpe_ann'])} "
        f"against the variance swap's {n(vs['sharpe_ann'])}; on {above['calendars_below_swap']} of the {S.H} single "
        f"calendars it has the lower one). At {-below['shift']:g} points it does not ({n(below['sharpe_ann'])})."
        + (
            " The one day of prices I have falls between the two, so I cannot say which side real prices are on."
            if between
            else ""
        )
        + " What the straddle clearly buys is a milder worst month, not a bigger premium."
        if below
        else "Even at the largest discount tried its Sharpe stays above the variance swap's over the same months."
    )
    ratio = sd["worst_ratio_calendars"]
    return [
        "## Collecting the premium with options instead",
        "",
        (
            "Variance swaps trade over the counter between institutions. Most traders collect the premium by selling "
            f"listed options and delta-hedging them, so a short at-the-money straddle was also sold at each of the "
            f"{sd['closes']:,} closes of {sd['period'][0][:4]}–{sd['period'][1][:4]}. It is priced at the same implied "
            "vol (VIX), hedged at every close with Black–Scholes deltas at that vol, and charged the same 0.5 vol point "
            f"cost plus 1 bp per unit of index traded for the hedge ({n(sd['mean_hedge_cost'])} vol points a month on "
            "average). Dividing by the straddle's vega when it is sold puts both in PnL per $1 of vega."
        ),
        "",
        "A hedged option is still a bet on realized variance, but each day counts in proportion to the option's "
        "dollar gamma, which peaks near the strike and collapses once the index runs away from it; the variance "
        "swap counts every day the same. " + attribution,
        "",
        R.table(
            rows,
            formats={
                "Sharpe": "{:.2f}",
                "skew": "{:.2f}",
                "worst month": "{:.1f}",
                "worst 5% (mean)": "{:.1f}",
                "max drawdown": "{:.1f}",
                "Kelly": "{:.2f}",
                "ruin at": "{:.2f}",
                "mu/sigma^2": "{:.2f}",
            },
        ),
        "",
        (
            "PnL is per $1 of vega a month, by calendar month. Kelly (exact), ruin and mu/sigma^2 are dollars of vega per "
            "$100 of capital; ruin is the size at which the worst month takes the whole account. On single calendars the "
            f"straddle's worst month is {n(100 * ratio['lo'])}% to {n(100 * ratio['hi'])}% of the variance swap's "
            f"(median {n(100 * ratio['median'])}%)."
        ),
        "",
        mp.picture("h_straddle", "Monthly PnL of the delta-hedged straddles against the variance swaps"),
        "",
        (
            f"The two move together (correlation {n(sd['corr'])}) until the index runs. The five worst closes to have sold "
            "a variance swap, leaving out any whose month overlaps a worse one:"
        ),
        "",
        R.table(
            [
                {
                    "sold on": w["date"],
                    "VIX": w["vix"],
                    "realized vol": w["realized"],
                    "gamma-weighted vol": w["eff_vol"],
                    "gamma exposure": w["exposure"],
                    "variance swap": w["var_swap"],
                    "straddle": w["straddle"],
                }
                for w in sd["worst"]
            ],
            formats={
                "VIX": "{:.1f}",
                "realized vol": "{:.1f}",
                "gamma-weighted vol": "{:.1f}",
                "gamma exposure": "{:.2f}",
                "variance swap": "{:.1f}",
                "straddle": "{:.1f}",
            },
        ),
        "",
        (
            "Gamma-weighted vol weights each day's move by the straddle's dollar gamma that day. Gamma exposure is the "
            "month's total dollar gamma relative to the average for a path that moves at the implied vol: about 2 if "
            "the index sat on the strike all month, below 1 if it spent more of the month far from the strike."
        ),
        "",
        (
            f"On {w0['date']}, VIX was {n(w0['vix'])} and the index then realized {n(w0['realized'])}. The "
            f"variance swap lost {n(-w0['var_swap'])} and the straddle {n(-w0['straddle'])}, {why}.{worse}"
        ),
        "",
        f"The milder tail raises the growth-optimal size {n(st['kelly']['v_star'] / vs['kelly']['v_star'])}x, to "
        f"{n(100 * st['kelly']['v_star'])} dollars of vega per $100 against {n(100 * vs['kelly']['v_star'])}. "
        + survival,
        "",
        price,
        "",
        R.table(
            [
                {
                    "priced at": "VIX" if s["shift"] == 0 else f"VIX {s['shift']:+g}",
                    "Sharpe": s["sharpe_ann"],
                    "mean PnL": s["mean_pnl"],
                    "worst month": s["worst_pnl"],
                    "Kelly": 100 * s["v_star"],
                }
                for s in sd["shifts"]
            ],
            formats={"Sharpe": "{:.2f}", "mean PnL": "{:.2f}", "worst month": "{:.1f}", "Kelly": "{:.2f}"},
        ),
        "",
        after,
        "",
    ]


COUNT = ("none", "one", "two", "three", "four", "five")


def timing_verdict(a: dict) -> str:
    """One sentence on whether any timing rule beats always selling, from the paired intervals."""
    n = R.num
    timed = [r for r in a["rules"] if r["gain"]]
    clear = [r for r in timed if r["gain"]["lo"] > 0]
    best = max(timed, key=lambda r: r["sharpe_ann"])
    g = best["gain"]
    head = (
        f"None of the {COUNT[len(timed)]} timing rules is shown to help"
        if not clear
        else f"Of the {COUNT[len(timed)]} timing rules, {COUNT[len(clear)]} beat always selling"
    )
    return (
        f"{head}: the best one, *{best['rule']}*, has a Sharpe of {n(best['sharpe_ann'])}, and the 95% interval for its "
        f"gain over always selling runs from {n(g['lo'])} to {n(g['hi'])}"
    )


def write(a: dict) -> str:
    n, P = R.num, R.prob
    rules = {r["rule"]: r for r in a["rules"]}
    al = rules["always"]
    kf, kp = a["kelly_full"], a["kelly_pre2008"]
    dsr, one, cov = a["dsr"], a["one_calendar"], a["coverage"]
    sd = a["straddle"]
    vs, st = sd["instruments"]["var_swap"], sd["instruments"]["straddle"]
    below = next((s for s in sd["shifts"] if s["sharpe_ann"] < vs["sharpe_ann"]), None)
    rng, swc = one["first_best_range"], vs["calendars"]
    timed_oct = min(a["worst_months"], key=lambda w: w["contango"])
    counts = [f"*{k}* on {v}" for k, v in one["best_rule_counts"].items()]
    lines = [
        "# 06 · The volatility risk premium: when does selling S&P volatility pay?",
        "",
        (
            "*Generated by `python -m markout.vol.report` from saved Yahoo Finance data (S&P 500, VIX and VIX3M "
            "daily closes); the data itself is not committed.*"
        ),
        "",
        (
            "**Question.** Options on the S&P 500 are usually priced for more movement than actually follows. How "
            "large is that premium, how often does collecting it go badly wrong, and does timing or sizing make it "
            "safe enough to trade?"
        ),
        "",
        f"**Answer.** From {a['period'][0][:4]} to {a['period'][1][:4]}, VIX exceeded the volatility the S&P then "
        f"realized over the next 21 trading days {n(100 * a['share_implied_above'])}% of the time, by "
        f"{n(a['mean_premium_vol'])} vol points on average (median {n(a['median_premium_vol'])}). Selling one month "
        f"of variance over and over since {COMMON[:4]} earned an annualized Sharpe of {n(al['sharpe_ann'])} with a "
        f"skew of {n(al['skew'])}: its worst month ({al['worst_date']}) lost {n(-al['worst_pnl'])} per $1 of vega, "
        f"against an average gain of {n(al['mean_pnl'])}. {timing_verdict(a)}; its Deflated Sharpe over the "
        f"{COUNT[len(a['rules'])]} rules tried is {P(dsr['dsr'])}. These figures sell 1/21 of the position at every "
        f"close. On a single monthly calendar the answer depends on the day it starts: *{one['first_best']}* scores "
        f"anywhere from {rng['lo']:.2f} to {rng['hi']:.2f} over the {S.H} possible days. Sizing matters more than "
        f"timing: the textbook Kelly fraction mu/sigma^2 asks for {n(kf['v_continuous'] / kf['v_star'])}x the "
        f"growth-optimal size on these fat-tailed outcomes, {n(kf['v_continuous'] / kf['v_max'])}x the size at which "
        "the worst month wipes out the account. Collected with delta-hedged straddles instead, the worst month of "
        f"{sd['period'][0][:4]}–{sd['period'][1][:4]} loses {n(-st['worst_pnl'])} rather than {n(-vs['worst_pnl'])} per "
        "$1 of vega, because a straddle's exposure fades once the index leaves the strike. But at-the-money options "
        "trade below VIX"
        + (
            f", and at a {-below['shift']:g}-point discount the straddle's Sharpe ({n(below['sharpe_ann'])}) is below the "
            f"variance swap's over the same months ({n(vs['sharpe_ann'])})."
            if below
            else ", which takes part of the premium away."
        ),
        "",
        "## Data and method",
        "",
        R.bullets(
            [
                (
                    "Daily closes of the S&P 500 index, VIX (implied volatility of 30-day S&P options, from 1990) and "
                    "VIX3M (93-day, from July 2006), from Yahoo Finance."
                ),
                (
                    "Implied variance is VIX squared: VIX is built by replicating a 30-day variance swap, so VIX^2 is that "
                    "swap's fair strike. Realized variance is the annualized sum of squared daily log returns over the next "
                    "21 trading days."
                ),
                (
                    "The strategy sells one month (21 trading days) of variance. Per $1 of vega notional, a short "
                    "variance swap struck at K that realizes R pays (K^2 - R^2) / (2K): at most K/2, unbounded below. A "
                    "cost of 0.5 vol points is charged on every trade (varied below)."
                ),
                (
                    "It is a ladder: 1/21 of the position is sold at every close, so a full position is always on and no "
                    "start day has to be chosen. PnL is booked day by day as the squared returns come in and added up by "
                    "calendar month. What a single monthly calendar would have said is shown separately."
                ),
                (
                    "Timing rules use only what is known at the close: the VIX/VIX3M term structure (sell only in "
                    "contango), and a HAR forecast of realized variance (Corsi 2009), refitted every month on samples whose "
                    "21-day window had already ended."
                ),
                f"Every rule is compared over the same {a['closes']:,} closes ({al['months']} calendar months) from "
                f"{COMMON[:7]}.",
            ]
        ),
        "",
        mp.picture("h_vix_vs_realized", "VIX against the realized volatility that followed"),
        "",
        "## Results",
        "",
        R.table(
            [
                {
                    "rule": r["rule"],
                    "closes sold": f"{100 * r['share_traded']:.0f}%",
                    "Sharpe": r["sharpe_ann"],
                    "95% CI": f"{n(r['sharpe_lo'])} to {n(r['sharpe_hi'])}",
                    "gain over always": (
                        f"{r['gain']['point']:+.2f} ({r['gain']['lo']:+.2f} to {r['gain']['hi']:+.2f})"
                        if r["gain"]
                        else ""
                    ),
                    "skew": r["skew"],
                    "worst month": r["worst_pnl"],
                    "max drawdown": r["max_drawdown"],
                    "total": r["total"],
                }
                for r in a["rules"]
            ],
            formats={
                "Sharpe": "{:.2f}",
                "skew": "{:.2f}",
                "worst month": "{:.1f}",
                "max drawdown": "{:.1f}",
                "total": "{:.1f}",
            },
        ),
        "",
        (
            "PnL is per $1 of vega held, by calendar month; annualized Sharpe uses 12 months a year. The gain is the "
            "difference in Sharpe from always selling, with a 95% interval that resamples the same months for both."
        ),
        "",
        mp.picture("h_cumulative", "Cumulative PnL of three of the rules"),
        "",
        mp.picture("h_pnl_hist", "Distribution of monthly PnL"),
        "",
        "**The months that hurt.** The five worst months for the always-sell rule, next to two of the timing rules:",
        "",
        R.table(
            [
                {
                    "month": w["month"],
                    "VIX before it": w["vix"],
                    "realized vol": w["realized"],
                    **{k: w[k] for k in a["shown"]},
                }
                for w in a["worst_months"]
            ],
            formats={"VIX before it": "{:.1f}", "realized vol": "{:.1f}", **{k: "{:.1f}" for k in a["shown"]}},
        ),
        "",
        "**Costs.** Annualized Sharpe by trading cost (vol points of strike per trade):",
        "",
        R.table(
            a["costs"],
            formats={k: "{:.2f}" for k in a["costs"][0] if k != "cost_vol"} | {"cost_vol": "{:g}"},
            headers={"cost_vol": "cost"},
        ),
        "",
        f"**Selection.** {COUNT[len(a['rules'])].capitalize()} rules were tried; the best one's Sharpe is deflated "
        f"against the best of {COUNT[len(a['rules'])]} tries by luck (SR* = "
        f"{n(dsr['sr_star'] * np.sqrt(S.ROLLS_PER_YEAR))} annualized). Deflated Sharpe {P(dsr['dsr'])}, from {dsr['T']} "
        f"months with skew {n(dsr['skew'])} and kurtosis {n(dsr['kurt'])}: the negative skew is part of why the "
        "deflation is severe.",
        "",
        f"**How far to trust the intervals.** A few crashes decide every number here, and resampling cannot invent a "
        f"crash that did not happen. If these {al['months']} months were the whole truth, intervals built this way "
        f"would cover the true gain of *{a['best_rule']}* {100 * cov['gain']:.0f}% of the time and the true Sharpe of "
        f"always selling {100 * cov['sharpe']:.0f}%, not 95% ({cov['reps']} simulated histories). They are too narrow, "
        "which makes the case for timing weaker, not stronger.",
        "",
        "## One calendar is not enough",
        "",
        (
            f"A strategy that sells once a month has to start on some day, and {S.H} are possible. Nothing in the data "
            "says which one is right, so the choice should not matter. It does:"
        ),
        "",
        mp.picture("h_start_days", "Sharpe ratio of each rule for every possible start day"),
        "",
        R.table(
            [
                {
                    "rule": r["rule"],
                    "lowest": r["calendars"]["lo"],
                    "median": r["calendars"]["median"],
                    "highest": r["calendars"]["hi"],
                    "ladder": r["sharpe_ann"],
                    "beats always on": "" if r["rule"] == "always" else f"{r['calendars']['above_always']} of {S.H}",
                    "worst month, lowest to highest": f"{r['calendars']['worst_pnl']['lo']:.0f} to "
                    f"{r['calendars']['worst_pnl']['hi']:.0f}",
                }
                for r in a["rules"]
            ],
            formats={k: "{:.2f}" for k in ("lowest", "median", "highest", "ladder")},
        ),
        "",
        (
            f"Until version 1.1 this report used one calendar, the one that starts on the first day of the sample "
            f"({one['first_day']}). On it *{one['first_best']}* had a Sharpe of {n(one['first'][one['first_best']])} and a "
            f"Deflated Sharpe of {P(one['first_dsr'])}, and the report concluded that timing helps. That was partly luck. The "
            f"day ranks {one['first_rank']} of {S.H} for that rule, and it "
            + (
                f"has the mildest worst month of all {S.H}"
                if one["first_worst_rank"] == 1
                else f"ranks {one['first_worst_rank']} of {S.H} for the mildest worst month"
            )
            + f": always selling lost {n(-one['first_worst'])}, against a median of {n(-one['worst_range']['median'])} and "
            f"{n(-one['worst_range']['lo'])} on the unluckiest calendar, which sold on {sd['worst'][0]['date']}."
        ),
        "",
        (
            f"The winner changes too: {', '.join(counts[:-1])} and {counts[-1]} of the {S.H} calendars. Its Deflated "
            f"Sharpe clears 0.95 on {one['dsr_above_95']} of them. The deflation did what it was asked: it was told about "
            f"{COUNT[len(a['rules'])]} rules, and nobody told it about the calendar. A choice that is not written down as "
            "a trial cannot be corrected for."
        ),
        "",
        "## Sizing: Kelly with a fat left tail",
        "",
        (
            f"On the {a['long_period'][0][:4]}–{a['long_period'][1][:4]} monthly outcomes of the always-sell rule, the "
            f"growth-optimal size is {n(100 * kf['v_star'])} dollars of vega per $100 of capital, computed exactly by "
            f"maximizing the mean log growth. The worst month caps any survivable size at {n(100 * kf['v_max'])}. The "
            f"familiar formula mu/sigma^2, which assumes small, roughly normal outcomes, says "
            f"{n(100 * kf['v_continuous'])}: far past the point of ruin. That holds for every single calendar as well, at "
            f"{n(swc['continuous_over_ruin']['lo'])}x to {n(swc['continuous_over_ruin']['hi'])}x the size that ruins it."
        ),
        "",
        f"Estimation risk makes it worse. Fitted on 1993–2007 alone, full Kelly is {n(100 * kp['v_star'])} per $100: "
        "that history had no month like the ones to come. "
        + (
            "Every fraction of it down to a quarter is wiped out after 2008. "
            if all(x["busted"] for x in a["kelly_after_2008"])
            else ""
        )
        + f"The worst month after 2007 ({a['post2008_worst']['date']}) lost {n(-a['post2008_worst']['pnl'])} per $1 of "
        f"vega, so only sizes below {n(a['survivable_vega_per_100'])} per $100, "
        f"{n(100 * a['survivable_share_of_pre2008_kelly'])}% of the pre-2008 Kelly size, would have survived it. On "
        f"single calendars, full Kelly is wiped out on {swc['busted']['full Kelly']} of {S.H}, half on "
        f"{swc['busted']['half Kelly']} and a quarter on {swc['busted']['quarter Kelly']}; the luckiest quarter still "
        f"loses {-100 * swc['best_quarter_drawdown']:.0f}% at its worst point.",
        "",
        R.table(
            [
                {
                    "sizing (fitted on 1993–2007)": s["sizing"],
                    "$ vega per $100": s["vega_per_100"],
                    "final wealth 2008–": "bust" if s["busted"] else s["final_wealth"],
                    "max drawdown": "-100%" if s["busted"] else f"{100 * s['max_drawdown']:.0f}%",
                }
                for s in a["kelly_after_2008"]
            ],
            formats={"$ vega per $100": "{:.2f}", "final wealth 2008–": "{:.2f}"},
        ),
        "",
        mp.picture("h_kelly", "Wealth paths under Kelly fractions chosen before 2008"),
        "",
        *straddle_section(sd),
        "## What this says",
        "",
        R.bullets(
            [
                (
                    "The premium is persistent and large, which is why selling index options is a real business. It is "
                    "paid for carrying a crash, and the crashes are the whole story of the risk."
                ),
                (
                    f"{timing_verdict(a).split(':')[0]}. Staying out when the term structure inverts avoids most of a "
                    "crash that is already under way, but crashes also start from calm markets: the contango rule lost "
                    f"{n(-timed_oct['contango'])} in {timed_oct['month']}."
                ),
                (
                    "The first day of a monthly calendar is a trial like any other. Selling a little at every close removes "
                    "it. A strategy that cannot be spread out should be reported for every start day, not one."
                ),
                (
                    "Kelly sizing on a payoff like this has to use the actual distribution, not mean and variance, and it "
                    "still depends on the worst month you have seen. Fractional Kelly is the price of not knowing the tail."
                ),
                "The instrument shapes the tail. A delta-hedged straddle's exposure fades as the index runs away from "
                f"the strike, which cuts the worst month to {n(100 * st['worst_pnl'] / vs['worst_pnl'])}% of the "
                f"variance swap's and raises the size Kelly allows {n(st['kelly']['v_star'] / vs['kelly']['v_star'])}x. "
                "But at-the-money options trade below VIX"
                + (
                    f", and a {-below['shift']:g}-point discount uses up the straddle's Sharpe advantage."
                    if below
                    else ", which eats into the straddle's premium."
                ),
            ]
        ),
        "",
        "## Limitations",
        "",
        R.bullets(
            [
                (
                    "VIX^2 is close to, not equal to, a tradable variance-swap strike: real strikes include a convexity and "
                    "skew adjustment and a dealer margin, which the cost line only approximates."
                ),
                (
                    "Open swaps are not marked to market: each day books that day's share of the premium and its squared "
                    "return. In a crash the mark on the remaining days falls at once, so a real account could be wiped out "
                    "earlier than shown here."
                ),
                (
                    "Realized variance uses daily closes (no intraday data), and index dividends are ignored (they barely "
                    "move variance)."
                ),
                (
                    "VIX closes at 16:15 and the S&P 500 at 16:00, New York time. A sale that reads the VIX close and is booked "
                    "at the index close uses up to 15 minutes that were still to come."
                ),
                (
                    "Trading this means SPX options or VIX futures, with their own margin, liquidity and roll costs; the "
                    "study measures the premium, not an executable strategy."
                ),
                (
                    "Five rules were tried on the same history; the Deflated Sharpe above accounts for that, not for the "
                    "wider literature this design draws on."
                ),
                (
                    "The straddle is priced at VIX (or a fixed discount to it) and hedged once a day at the close with "
                    "Black–Scholes deltas, with r = q = 0. A real book would hedge futures during the day, and option spreads "
                    "widen in exactly the months that hurt."
                ),
            ]
        ),
        "",
        "## Reproduce",
        "",
        "```bash",
        "python -m markout.vol.data     # download once",
        "python -m markout.vol.report",
        "```",
    ]
    return "\n".join(lines)


def monthly_pnl(months: pd.Series) -> dict:
    """The variance-swap PnL of every calendar month: the site's sizing lab replays it in the
    browser, so the page can be rebuilt from the results without the raw index data."""
    return {"dates": [str(t.end_time.date()) for t in months.index], "var_swap": months.to_numpy()}


def main() -> None:
    if not data.available():
        raise SystemExit("index data missing: run `python -m markout.vol.data` first")
    fr = vrp.frame(data.load())
    a, months, by_day, long_months = analyse(fr)
    a["straddle"], both = straddle_analysis(fr)
    figures(fr, a, months, by_day, long_months, both)
    results.save("vol_premium", a)
    results.save("vol_monthly", monthly_pnl(long_months))
    R.write("06_vol_premium", write(a))
    print("wrote reports/06_vol_premium.md")


if __name__ == "__main__":
    main()
