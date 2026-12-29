"""Intervals from ten days: textbook values, and how often they hold the truth."""

from __future__ import annotations

import numpy as np
import pytest

from markout.evaluation.bootstrap import mean_ci as bootstrap_ci
from markout.evaluation.days import jackknife_ci, mean_ci

TEN = np.array([1.0, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 8.5])


def test_textbook_interval():
    c = mean_ci(TEN)
    half = 2.2622 * TEN.std(ddof=1) / np.sqrt(10)  # 97.5% point of Student's t with 9 degrees of freedom
    assert c["mean"] == pytest.approx(4.0) and c["n"] == 10
    assert (c["lo"], c["hi"]) == (pytest.approx(4 - half, abs=1e-4), pytest.approx(4 + half, abs=1e-4))
    assert mean_ci(TEN, level=0.8)["hi"] < c["hi"]


def test_missing_days_and_too_few():
    assert mean_ci([1.0, None, 2.0, float("nan"), 6.0]) == mean_ci([1.0, 2.0, 6.0])
    assert mean_ci([1.0, 3.0]) == {"mean": 2.0, "n": 2, "lo": None, "hi": None}
    assert np.isnan(mean_ci([])["mean"])
    with pytest.raises(ValueError, match="three days"):
        jackknife_ci(lambda k: 0.0, 2)


def test_leaving_out_days_agrees_with_the_plain_average_and_handles_a_ratio():
    assert jackknife_ci(lambda k: TEN[k].mean(), 10) == pytest.approx(mean_ci(TEN))
    rng = np.random.default_rng(0)
    held, runs = 0, 2000
    for _ in range(runs):  # fills of ten days: how many, and what they earned; the ratio of the sums is known
        n = rng.uniform(50, 150, 10)
        earned = -0.7 * n + rng.normal(0, 20, 10)
        c = jackknife_ci(lambda k, a=earned, b=n: a[k].sum() / b[k].sum(), 10)
        held += c["lo"] <= -0.7 <= c["hi"]
    assert 0.93 < held / runs < 0.97


def test_the_bootstrap_is_too_narrow_for_ten_days():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(1500, 10))
    student = np.mean([(c := mean_ci(v))["lo"] <= 0 <= c["hi"] for v in x])
    boot = np.mean([(c := bootstrap_ci(v, n_boot=400, block=1.0))["lo"] <= 0 <= c["hi"] for v in x])
    assert 0.935 < student < 0.965
    assert boot < 0.92
