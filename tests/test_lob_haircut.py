"""The correction for touch fills: the numbers in the code are the ones report 11 fitted."""

import json

import numpy as np
import pytest

from markout import cli, results
from markout.lob import haircut as h


def test_the_constants_are_the_fitted_ones():
    r = results.load("whole_exchange")
    assert r is not None
    fix = r["correction"]
    assert fix["best_form"] == "touch markout"
    level, slope = fix["coefficients"]["touch markout"]
    assert (round(level, 3), round(slope, 3)) == (h.LEVEL, h.SLOPE)
    assert list(h.RANGE) == [round(fix["range"][k], 3) for k in ("low", "high")]
    assert round(fix["kept"]["share"], 2) == h.KEPT
    assert fix["range"]["covers"] == pytest.approx(0.9, abs=0.02)  # on the half it was not fitted on
    for at in fix["by_horizon"].values():  # "marked 0.1 to 60 seconds after the fill"
        assert at["median_half_spreads"] < 0.075 and at["covers"] == pytest.approx(0.9, abs=0.02)


def test_it_takes_off_a_share_of_the_half_spread():
    q = h.haircut(0.5, 3.0)
    assert q.markout == pytest.approx(0.5 - h.LEVEL * 3 - h.SLOPE * 0.5)
    assert q.low < q.markout < q.high < 0.5
    assert np.isclose(q.high - q.low, 3 * (h.RANGE[1] - h.RANGE[0]))
    for k in (0.1, 7.0):  # the unit does not matter
        assert h.haircut(0.5 * k, 3 * k).markout == pytest.approx(k * q.markout)
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="half-spread"):
            h.haircut(0.5, bad)


def test_it_says_when_touch_fills_claim_too_much():
    assert not h.haircut(0.5, 3.0).too_good and not h.haircut(-2.0, 3.0).too_good
    assert h.haircut(0.7, 3.0).too_good  # more than a fifth of the half-spread
    bold = results.load("whole_exchange")["correction"]["too_good"]
    assert bold["above"] == h.TOO_GOOD and bold["stock_days"] > 50
    assert bold["below"] == pytest.approx(0.5, abs=0.02)  # "on half of such stock-days"
    assert bold["yet_loses"] / bold["says_gain"] > 0.8  # "in most cases"


def test_the_command(capsys):
    assert cli.main(["haircut", "--touch", "0.5", "--half-spread", "3", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["queue_markout_bps"] == h.haircut(0.5, 3.0).markout and out["shares_kept"] == h.KEPT
    assert cli.main(["haircut", "--touch", "0.5", "--half-spread", "3"]) == 0
    out = capsys.readouterr().out
    assert "in the queue, about (bps)" in out and "Careful" not in out
    assert cli.main(["haircut", "--touch", "4.17", "--half-spread", "7.89"]) == 0  # SIRI: the queue paid -4.47
    assert "Careful: touch fills claim more than a fifth of the half-spread" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="above zero"):
        cli.main(["haircut", "--touch", "0.5", "--half-spread", "0"])
