"""The rule language picks the rows it says, and refuses everything that is not a rule."""

import numpy as np
import pytest

from markout.lob.rules import LONGEST, pick

rng = np.random.default_rng(3)
X = {"a": rng.normal(size=400), "b": rng.normal(size=400), "spread_ticks": rng.integers(1, 5, 400).astype(float)}
A, B, S = X.values()


@pytest.mark.parametrize(
    "rule, expect",
    [
        ("a > 0.5", A > 0.5),
        ("a > 0.5 and spread_ticks <= 2", (A > 0.5) & (S <= 2)),
        ("not (a > 0.5 or b < -1)", ~((A > 0.5) | (B < -1))),
        ("-1 < a <= 1", (A > -1) & (A <= 1)),
        ("abs(a) - 2 * b > max(a, 0.1) / 3", np.abs(A) - 2 * B > np.maximum(A, 0.1) / 3),
        ("min(a, b) >= -.5 and a != b", (np.minimum(A, B) >= -0.5) & (A != B)),
        ("spread_ticks == 1", S == 1),
        ("1 > 0", np.ones(400, bool)),
        ("a > 0 / 0", np.zeros(400, bool)),  # a comparison with "not a number" picks nothing, without a warning
        ("  a>0  ", A > 0),
        ("-" * 900 + "a > 0", A > 0),  # deep, but still a rule
    ],
)
def test_picks_what_it_says(rule, expect):
    got = pick(rule, X)
    assert got.dtype == bool and got.shape == (400,) and np.array_equal(got, expect)
    got[:] = False  # the caller may write into it
    assert np.array_equal(pick(rule, X), expect)


@pytest.mark.parametrize(
    "rule, why",
    [
        ("", "cannot read"),
        ("a >", "cannot read"),
        ("a = 1", "cannot read"),
        ("a > 1; b", "cannot read"),
        ("a", "need comparisons"),
        ("a and b > 0", "need comparisons"),
        ("(a > 0) + 1 > 0", "cannot be used as a number"),
        ("c > 0", "no column named 'c'; there are a, b, spread_ticks"),
        ("abs(a, b) > 0", "abs takes 1 value"),
        ("max(a) > 0", "max takes 2 values"),
        ("abs(x=a) > 0", "a rule compares"),
        ("a ** 9 ** 9 > 0", "a rule compares"),
        ("a // 1 > 0", "a rule compares"),
        ("a > 'b'", "a rule compares"),
        ("a > True", "a rule compares"),
        ("a in (1, 2)", "a rule compares"),
        ("a if b > 0 else b", "a rule compares"),
        ("__import__('os').system('true')", "a rule compares"),
        ("a.__class__ > 0", "a rule compares"),
        ("a[0] > 0", "a rule compares"),
        ("(lambda: a)() > 0", "a rule compares"),
        ("[x for x in a] > 0", "a rule compares"),
        ("(y := a) > 0", "a rule compares"),
        ("f'{a}' > 0", "a rule compares"),
        ("open('/etc/hosts') > 0", "a rule compares"),
        ("a > 0" + " and a > 0" * 200, f"longer than {LONGEST}"),
        ("(" * 300 + "a" + ")" * 300 + " > 0", "nested too deeply|cannot read"),
    ],
)
def test_refuses_the_rest_and_says_why(rule, why):
    with pytest.raises(ValueError, match=why):
        pick(rule, X)
