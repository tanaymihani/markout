"""Intervals from a handful of days.

Reports 07 to 10 have ten days. Orders of one day share its news, so a day counts as one observation, however many
orders it holds. With ten of them the percentile bootstrap (`bootstrap.mean_ci`) is too narrow: its 95% interval holds
the truth about 90% of the time. Student's t knows that the spread was estimated from ten values as well, and comes
close to 95% (`tests/test_evaluation_days.py` measures both).

What no interval here covers: other stocks, and years unlike the ones these days come from.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import stats


def _around(centre: float, values: np.ndarray, level: float) -> dict:
    half = float(stats.t.ppf(0.5 + level / 2, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values)))
    return {"mean": centre, "n": len(values), "lo": centre - half, "hi": centre + half}


def mean_ci(x: np.ndarray | list[float], level: float = 0.95) -> dict:
    """Average of one value per day, with Student's t interval. Missing days are dropped; below three days there is no
    interval (None)."""
    v = np.asarray([y for y in x if y is not None and np.isfinite(y)], dtype=float)
    if len(v) < 3:
        return {"mean": float(v.mean()) if len(v) else float("nan"), "n": len(v), "lo": None, "hi": None}
    return _around(float(v.mean()), v, level)


def jackknife_ci(stat: Callable[[np.ndarray], float], n: int, level: float = 0.95) -> dict:
    """The same for a number that is not an average of the days, such as a ratio of two sums.

    `stat` gets the days to use, as indices, and is called once with all n and once without each of them. What a day
    changes becomes its value (Tukey's pseudo-values), and those are treated like the values above. For a plain average
    the two functions agree exactly."""
    if n < 3:
        raise ValueError("an interval needs at least three days")
    every = np.arange(n)
    whole = float(stat(every))
    without = np.array([stat(np.delete(every, k)) for k in range(n)], dtype=float)
    return _around(whole, n * whole - (n - 1) * without, level)
