"""Volatility risk premium: the math, the walk-forward forecast, sizing."""

import numpy as np
import pandas as pd
import pytest

from markout.options import bs
from markout.vol import straddle as ST
from markout.vol import strategy as S
from markout.vol import vrp


def returns(n=1200, sigma=0.01, seed=0):
    idx = pd.bdate_range("2000-01-03", periods=n)
    return pd.Series(np.random.default_rng(seed).normal(0, sigma, n), index=idx)


def test_forward_realized_variance_uses_the_next_h_days_only():
    r = pd.Series(np.arange(1, 31, dtype=float) / 100, index=pd.bdate_range("2020-01-01", periods=30))
    rv = vrp.forward_rv(r, h=5)
    assert rv.iloc[0] == pytest.approx(252 / 5 * sum((np.arange(2, 7) / 100) ** 2))
    assert rv.iloc[-5:].isna().all()


def test_short_variance_payoff():
    assert S.short_var_pnl(20.0, 20.0) == pytest.approx(0.0)
    assert S.short_var_pnl(20.0, 0.0) == pytest.approx(10.0)  # capped at K/2
    assert S.short_var_pnl(20.0, 40.0) == pytest.approx((400 - 1600) / 40)  # unbounded below
    assert S.short_var_pnl(20.0, 20.0, cost_vol=0.5) == pytest.approx(-0.5)


def test_har_forecast_never_sees_the_future():
    r = returns()
    f = vrp.har_forecast(r, h=21, min_train=500)
    t = 900
    r2 = r.copy()
    r2.iloc[t + 1 :] = np.random.default_rng(9).normal(0, 0.05, len(r) - t - 1)  # a different future
    f2 = vrp.har_forecast(r2, h=21, min_train=500)
    np.testing.assert_allclose(f.iloc[: t + 1].to_numpy(), f2.iloc[: t + 1].to_numpy(), equal_nan=True)


def test_har_recovers_a_constant_variance():
    r = returns(sigma=0.01)
    f = vrp.har_forecast(r, h=21, min_train=500).dropna()
    assert f.mean() == pytest.approx(252 * 0.01**2, rel=0.1)


def test_rules_use_the_term_structure_and_the_forecast():
    row = lambda **k: pd.Series({"vix": 20.0, "vix3m": 22.0, "iv2": 0.04, "har": 0.03, **k})  # noqa: E731
    assert S.Rule("c", use_contango=True).trade(row())
    assert not S.Rule("c", use_contango=True).trade(row(vix3m=18.0))
    assert S.Rule("h", har_tau=0.0).trade(row())
    assert not S.Rule("h", har_tau=0.3).trade(row())  # premium 25% < 30%
    assert not S.Rule("h", har_tau=0.0).trade(row(har=float("nan")))


def frame(n=400, seed=2, vix=20.0):
    """Lognormal index with a VIX that wanders around `vix` and a term structure that flips now and then."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2000-01-03", periods=n)
    v = vix * np.exp(np.cumsum(rng.normal(0, 0.03, n)) - np.linspace(0, 0.1, n))
    spx = 100 * np.exp(np.cumsum(rng.normal(0, 0.012, n)))
    return vrp.frame(pd.DataFrame({"spx": spx, "vix": v, "vix3m": v + rng.normal(0.5, 1.0, n)}, index=idx))


def test_the_days_of_a_swap_add_up_to_its_payoff():
    fr = frame()
    for rule in (S.Rule("always"), S.Rule("contango", use_contango=True)):
        days, traded = S.swap_days(fr, rule, "2000-01-03", cost_vol=0.5)
        assert days.shape[1] == S.H and 0 < traded.mean() <= 1
        for k in (0, 7, 20):  # any single calendar is every H-th row
            one = S.run(fr, rule, "2000-01-03", cost_vol=0.5, offset=k)
            pd.testing.assert_series_equal(days.iloc[k :: S.H].sum(axis=1), one["pnl"], check_names=False)


def test_the_ladder_holds_every_start_day_with_the_same_weight():
    fr = frame()
    rule = S.Rule("contango", use_contango=True)
    days, _ = S.swap_days(fr, rule, "2000-01-03")
    months = S.ladder(days, fr.index)
    totals = [S.run(fr, rule, "2000-01-03", offset=k)["pnl"].sum() for k in range(S.H)]
    assert months.sum() == pytest.approx(np.mean(totals))
    assert months.index.is_monotonic_increasing and months.index.is_unique
    # booked on the day it is earned: shocking one day's return moves that month's PnL and no other
    d = fr.index[150]
    shocked = fr.copy()
    shocked.loc[d, "r"] = 0.2
    moved = S.ladder(S.swap_days(shocked, rule, "2000-01-03")[0], fr.index) - months
    assert moved[d.to_period("M")] < -1.0
    assert moved.drop(d.to_period("M")).abs().max() < 1e-12


def test_a_swap_never_books_a_day_before_it_was_sold():
    fr = frame()
    days, _ = S.swap_days(fr.loc[:], S.Rule("always"), "2000-06-01", "2000-06-01", cost_vol=0.0)
    r = fr["r"].to_numpy()
    at = fr.index.get_loc(pd.Timestamp("2000-06-01"))
    k = fr["vix"].iloc[at]
    np.testing.assert_allclose(days.iloc[0], (k**2 - 252 * (100 * r[at + 1 : at + 22]) ** 2) / (2 * k * 21))


def test_exact_kelly_matches_the_binary_bet_and_mu_sigma2_overbets_fat_tails():
    # win 1 with prob 0.6, lose 1 with prob 0.4: Kelly f* = 0.6 - 0.4 = 0.2
    pnl = np.array([1.0] * 60 + [-1.0] * 40)
    assert S.kelly_exact(pnl)["v_star"] == pytest.approx(0.2, abs=0.002)
    # many small gains, one large loss: mean/variance asks for far more than the exact optimum
    tail = np.array([1.0] * 99 + [-60.0])
    k = S.kelly_exact(tail)
    assert k["v_continuous"] > k["v_star"] and k["v_star"] < k["v_max"] <= 1 / 60


def test_ruin_is_absorbing():
    w = S.wealth_path(np.array([1.0, -200.0, -200.0, 5.0]), v=0.01)
    assert w[1] == 0.0 and w[2] == 0.0 and w[3] == 0.0  # two losses do not multiply back to positive
    assert S.max_drawdown(w) == -1.0


# ---- the delta-hedged straddle -------------------------------------------------------


def straddle_value(sigma, T=21 / 252):
    return bs.price(1.0, 1.0, T, 0.0, 0.0, sigma, "call") + bs.price(1.0, 1.0, T, 0.0, 0.0, sigma, "put")


def test_straddle_keeps_the_premium_when_nothing_moves():
    m = ST.hedge_month(np.zeros(21), 0.20)
    assert m["gross"] == pytest.approx(m["premium_per_vega"])  # no payoff, no hedge PnL
    assert m["premium_per_vega"] == pytest.approx(20.0, rel=0.01)  # an ATM straddle costs about vega x sigma
    assert m["eff_vol"] == 0.0
    assert 1.5 < m["exposure"] < 2.0  # pinned at the strike: about twice an average month's dollar gamma


def test_hedged_straddle_earns_the_price_difference_on_average():
    # zero-drift paths at 15% vol, straddle sold at 20%: whatever the hedge does, the mean PnL is V(20%) - V(15%)
    rng = np.random.default_rng(0)
    real, implied, n = 0.15, 0.20, 4000
    paths = rng.normal(-0.5 * real**2 / 252, real / np.sqrt(252), size=(n, 21))
    pnl = np.array([ST.hedge_month(p, implied)["gross"] for p in paths])
    vega_pt = 2 * bs.vega(1.0, 1.0, 21 / 252, 0.0, 0.0, implied) / 100
    expected = (straddle_value(implied) - straddle_value(real)) / vega_pt
    assert pnl.mean() == pytest.approx(expected, abs=3 * pnl.std() / np.sqrt(n))


def test_gamma_theta_attribution_tracks_the_hedged_pnl():
    rng = np.random.default_rng(1)
    months = [ST.hedge_month(rng.normal(0, 0.20 / np.sqrt(252), 21), 0.20) for _ in range(500)]
    gross, attribution = (np.array([m[k] for m in months]) for k in ("gross", "attribution"))
    assert np.corrcoef(gross, attribution)[0, 1] > 0.9


def test_straddle_months_line_up_with_the_variance_swap():
    idx = pd.bdate_range("2000-01-03", periods=300)
    spx = pd.Series(100 * np.exp(np.cumsum(np.random.default_rng(2).normal(0, 0.01, 300))), index=idx)
    fr = vrp.frame(pd.DataFrame({"spx": spx, "vix": 20.0, "vix3m": np.nan}))
    res = ST.run(fr, "2000-01-03", cost_vol=0.0, hedge_bps=0.0)
    assert list(res.index) == list(S.rolls(fr, "2000-01-03").index)
    d = res.index[1]
    p = fr.index.get_loc(d)
    month = fr["r"].to_numpy()[p + 1 : p + 22]  # the returns behind the swap's realized vol
    assert 100 * np.sqrt(252 / 21 * np.sum(month**2)) == pytest.approx(res.loc[d, "rv_vol"])
    assert res.loc[d, "straddle"] == pytest.approx(ST.hedge_month(month, 0.20)["pnl"])
    assert res.loc[d, "var_swap"] == pytest.approx(float(S.short_var_pnl(20.0, res.loc[d, "rv_vol"])))
    costly = ST.run(fr, "2000-01-03", cost_vol=0.0, hedge_bps=1.0)
    assert (costly["straddle"] < res["straddle"]).all()  # every month trades the hedge
    cheap = ST.run(fr, "2000-01-03", cost_vol=0.0, hedge_bps=0.0, vol_shift=-2.0)
    assert cheap["straddle"].mean() < res["straddle"].mean()


def test_the_days_of_a_hedged_straddle_add_up_to_its_month():
    rng = np.random.default_rng(3)
    for bps in (0.0, 1.0, 25.0):
        m = ST.hedge_month(rng.normal(0, 0.015, 21), 0.18, hedge_bps=bps)
        assert len(m["daily"]) == 21
        assert m["daily"].sum() == pytest.approx(m["pnl"])
    quiet = ST.hedge_month(np.zeros(21), 0.20)["daily"]
    assert (quiet > 0).all() and quiet[-1] == quiet.max()  # time decay, fastest on the last day


def test_straddles_sold_at_every_close_contain_every_calendar():
    fr = frame(n=200)
    each, days = ST.every_close(fr, "2000-01-03", vol_shift=-1.0)
    np.testing.assert_allclose(days.sum(axis=1), each["straddle"])
    for k in (0, 13):
        pd.testing.assert_frame_equal(each.iloc[k :: S.H], ST.run(fr, "2000-01-03", vol_shift=-1.0, offset=k))
    swaps, _ = S.swap_days(fr, S.Rule("always"), "2000-01-03")
    np.testing.assert_allclose(swaps.sum(axis=1), each["var_swap"])
