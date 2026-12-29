"""A stylized short-variance strategy: sell one month (21 trading days) of S&P 500 variance, over and over.

Per $1 of vega notional, a short variance swap struck at K (vol points) that realizes R
pays
    pnl = (K^2 - R^2) / (2K) - cost,
which is zero when R = K, at most K/2 when nothing moves, and unbounded below: selling
variance is selling insurance. K is VIX at the roll (VIX^2 is the 30-day variance-swap
rate it replicates) and R is the S&P 500's realized vol over the next 21 trading days.

Selling once a month means choosing which of 21 trading days the calendar starts on, and the
result depends on that choice (report 06). `ladder` removes it: 1/21 of the position is sold
at every close, so every start day is in it with the same weight. `run` is one calendar.

Timing rules, all using only what is known at the close when the swap is sold:
- always:    sell every month (the baseline);
- contango:  sell only when VIX < VIX3M (an upward-sloping term structure; inversion
             signals stress);
- har(tau):  sell only when the premium the HAR forecast implies, IV^2 - forecast RV,
             exceeds tau * IV^2.
Sizing is studied separately: the growth-optimal (Kelly) vega per dollar of capital is
computed exactly on the empirical monthly outcomes, because mu / sigma^2 is badly wrong
for a payoff with a fat left tail.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from markout.vol.vrp import H

ROLLS_PER_YEAR = 252 / H


@dataclass(frozen=True)
class Rule:
    name: str
    use_contango: bool = False
    har_tau: float | None = None

    def trade(self, row) -> bool:
        if self.use_contango and not (pd.notna(row.vix3m) and row.vix < row.vix3m):
            return False
        if self.har_tau is not None:
            if pd.isna(row.har):
                return False
            if row.iv2 - row.har <= self.har_tau * row.iv2:
                return False
        return True


RULES = [
    Rule("always"),
    Rule("contango", use_contango=True),
    Rule("har (premium > 0)", har_tau=0.0),
    Rule("har (premium > 25%)", har_tau=0.25),
    Rule("har + contango", use_contango=True, har_tau=0.0),
]


def short_var_pnl(k_vol: np.ndarray, r_vol: np.ndarray, cost_vol: float = 0.0) -> np.ndarray:
    k_vol, r_vol = np.asarray(k_vol, float), np.asarray(r_vol, float)
    return (k_vol**2 - r_vol**2) / (2 * k_vol) - cost_vol


def rolls(fr: pd.DataFrame, start: str, end: str | None = None, offset: int = 0) -> pd.DataFrame:
    """Non-overlapping roll dates every H trading days with a complete forward window, starting on
    trading day `offset` (0 to H - 1) of the period."""
    d = fr.loc[start:end].dropna(subset=["rv"])
    return d.iloc[offset::H]


def run(
    fr: pd.DataFrame, rule: Rule, start: str, end: str | None = None, cost_vol: float = 0.5, offset: int = 0
) -> pd.DataFrame:
    """One monthly calendar: the whole position is sold every H trading days."""
    r = rolls(fr, start, end, offset)
    traded = np.array([rule.trade(row) for row in r.itertuples()])
    pnl = np.where(traded, short_var_pnl(r["vix"].to_numpy(), r["rv_vol"].to_numpy(), cost_vol), 0.0)
    return pd.DataFrame({"vix": r["vix"], "rv_vol": r["rv_vol"], "traded": traded, "pnl": pnl}, index=r.index)


def swap_days(
    fr: pd.DataFrame, rule: Rule, start: str, end: str | None = None, cost_vol: float = 0.5
) -> tuple[pd.DataFrame, np.ndarray]:
    """What the swap sold at each close earns on each of the next H days, per $1 of its vega (zero
    where the rule stays out), and whether the rule sold.

    A swap struck at K collects K / (2H) a day and pays 252 r^2 / (2KH) for that day's return r in
    points; its H days add up to `short_var_pnl`. The cost falls on the first day."""
    d = fr.loc[start:end].dropna(subset=["rv"])
    traded = np.array([rule.trade(row) for row in d.itertuples()])
    after = fr.index.get_indexer(d.index)[:, None] + 1 + np.arange(H)
    k = d["vix"].to_numpy()[:, None]
    pnl = (k**2 - 252 * (100 * fr["r"].to_numpy()[after]) ** 2) / (2 * k * H)
    pnl[:, 0] -= cost_vol
    return pd.DataFrame(np.where(traded[:, None], pnl, 0.0), index=d.index), traded


def ladder(days: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.Series:
    """PnL per calendar month of selling 1/H of the position at every close.

    `days` holds one row per close and one column per day held (`swap_days`, `straddle.every_close`);
    `calendar` is the full list of trading days. The total equals the average total of the H monthly
    calendars. The position builds up over the first H days and runs off over the last H."""
    at, h = calendar.get_indexer(days.index), days.shape[1]
    pnl = np.zeros(len(calendar))
    for j, col in enumerate(days.to_numpy().T):
        pnl[at + 1 + j] += col / h
    live = slice(at[0] + 1, at[-1] + 1 + h)
    out = pd.Series(pnl[live], index=calendar[live])
    return out.groupby(out.index.to_period("M")).sum()


def stats(pnl: pd.Series) -> dict:
    """Summary of a monthly PnL series, indexed by roll date (`run`) or by month (`ladder`)."""
    p = pnl.to_numpy()
    sd = p.std(ddof=1)
    cum = np.cumsum(p)
    dd = cum - np.maximum.accumulate(np.maximum(cum, 0.0))
    worst = pnl.idxmin()
    tail = np.sort(p)[: max(1, int(0.05 * len(p)))]
    return {
        "months": int(len(p)),
        "mean_pnl": float(p.mean()),
        "sd_pnl": float(sd),
        "sharpe_ann": float(p.mean() / sd * np.sqrt(ROLLS_PER_YEAR)) if sd > 0 else 0.0,
        "skew": float(((p - p.mean()) ** 3).mean() / sd**3) if sd > 0 else 0.0,
        "worst_pnl": float(p.min()),
        "worst_date": str(worst.date()) if isinstance(worst, pd.Timestamp) else str(worst),
        "cvar5": float(tail.mean()),
        "max_drawdown": float(dd.min()),
        "total": float(cum[-1]),
    }


def kelly_exact(pnl: np.ndarray, grid: np.ndarray | None = None) -> dict:
    """Growth-optimal vega per $1 of capital, v*, maximizing mean log(1 + v * pnl) over the
    empirical outcomes. v must keep 1 + v * min(pnl) > 0: the worst month bounds it."""
    pnl = np.asarray(pnl, float)
    vmax = 0.999 / max(-pnl.min(), 1e-9)
    grid = np.linspace(0, vmax, 2001) if grid is None else grid
    g = np.array([np.mean(np.log1p(v * pnl)) for v in grid])
    i = int(np.argmax(g))
    mu, var = pnl.mean(), pnl.var(ddof=1)
    return {
        "v_star": float(grid[i]),
        "growth_star": float(g[i]),
        "v_max": float(vmax),
        "v_continuous": float(mu / var) if var > 0 else None,
    }


def wealth_path(pnl: np.ndarray, v: float) -> np.ndarray:
    """Wealth after each month at v dollars of vega per dollar of capital. Ruin is absorbing:
    once a month's loss exceeds the account, wealth stays at zero (two losing months must
    not multiply back to a positive number)."""
    growth = np.maximum(1 + v * np.asarray(pnl, float), 0.0)
    return np.cumprod(growth)


def max_drawdown(w: np.ndarray) -> float:
    w = np.asarray(w, float)
    peak = np.maximum.accumulate(np.maximum(w, 1e-300))
    return float((w / peak - 1).min())
