"""The models of report 10: a planted signal is found, a shuffled one is not, and the scores add up."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from markout.learn import data as D
from markout.learn import study
from markout.learn.models import OWN_QUEUE, Data, Table, Trees


def planted(n: int, seed: int, shuffled: bool = False) -> Data:
    """Orders worth something when their own queue is short, seen through a lot of noise."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(2 * n, len(D.FEATURES))).astype(np.float32)
    x[:, D.FEATURES.index("imbalance")] = rng.uniform(-1, 1, 2 * n)
    worth = np.where(x[:, OWN_QUEUE] < -1, 1.0, -0.5)
    if shuffled:
        worth = rng.permutation(worth)
    value = np.repeat((worth + rng.normal(0, 2, 2 * n))[:, None], len(D.LABELS), 1)
    return Data(
        x=x,
        events=np.zeros((n, 0, len(D.EVENT_COLUMNS)), np.int8),
        decision=np.tile(np.arange(n), 2),
        side=np.repeat([1, -1], n),
        stock=np.zeros(2 * n, dtype=int),
        value=value,
        filled=(value > 0).astype(float),
        scale=np.ones(2 * n),
    )


@pytest.mark.parametrize("model", [Table(), Trees(seeds=2, smallest_leaf=100)])
def test_a_planted_signal_is_found_and_a_shuffled_one_is_not(model):
    test = planted(5000, 2)
    truth = np.where(test.x[:, OWN_QUEUE] < -1, 1.0, -0.5)
    guess = model.fit(planted(10_000, 0), planted(3000, 1), "fifo").predict(test)[0].mean(0)
    assert np.mean((guess > 0) == (truth > 0)) > 0.97
    assert abs(guess - truth).mean() < 0.15
    nothing = (
        model.fit(planted(10_000, 0, shuffled=True), planted(3000, 1, shuffled=True), "fifo").predict(test)[0].mean(0)
    )
    assert abs(np.corrcoef(nothing, truth)[0, 1]) < 0.1 or nothing.std() < 0.05
    assert abs(nothing.mean() - truth.mean()) < 0.1


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="PyTorch is an optional extra")
def test_the_network_reads_the_messages_from_the_side_of_the_order():
    """The signal sits in the messages alone: which side sent most of the last seven. The same message must
    count for the buy and against the sell. Runs in its own process, because LightGBM and PyTorch do not share one."""
    script = """
        import numpy as np
        from markout.learn import data as D
        from markout.learn.models import Data, Network

        def orders(n, seed):
            rng = np.random.default_rng(seed)
            events = np.zeros((n, D.EVENTS, len(D.EVENT_COLUMNS)), np.int8)
            events[..., 0] = 16 * rng.choice([-1, 1], (n, D.EVENTS))
            who = np.sign(events[:, -7:, 0].astype(int).sum(1))  # an odd number, so there is always a majority
            side = np.repeat([1, -1], n)
            worth = side * np.tile(who, 2)
            value = np.repeat((worth + rng.normal(0, 1, 2 * n))[:, None], len(D.LABELS), 1)
            x = rng.normal(size=(2 * n, len(D.FEATURES))).astype(np.float32)
            return Data(x, events, np.tile(np.arange(n), 2), side, np.zeros(2 * n, int), value, (value > 0) * 1.0, np.ones(2 * n)), worth

        (a, _), (b, _), (c, worth) = orders(8000, 0), orders(1000, 1), orders(1000, 2)
        for messages in (True, False):
            m = Network(seeds=1, width=16, depth=2, batch=256, epochs=3, rate=3e-3, device="cpu", messages=messages)
            guess = m.fit(a, b, "touch").predict(c)[0].mean(0)
            print(np.mean((guess > 0) == (worth > 0)))
    """
    out = subprocess.run([sys.executable, "-c", textwrap.dedent(script)], capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    reads, blind = map(float, out.stdout.split())
    assert reads > 0.9 and 0.4 < blind < 0.6


def test_every_day_is_tested_once_and_never_seen_before():
    days = [f"2019-01-{k:02d}" for k in range(1, 11)]
    blocks = study.blocks(days)
    assert sorted(d for _, _, test in blocks for d in test) == days
    for learn, stop, test in blocks:
        assert len(learn) == 7 and not {stop, *test} & set(learn) and stop not in test
        assert min(abs(days.index(stop) - days.index(d)) for d in test) == 1  # the day next to the block


def test_scores_by_hand():
    """Four orders in the real queue, worth 3, -1, 0 (not filled) and -2 bps. The model posts the first two."""
    zero = np.zeros(4)
    x = np.zeros((4, len(D.FEATURES)))  # a tick is one basis point, so the rebate is 0.2 bps a share
    o = D.Orders(
        side=np.array([1, 1, -1, -1]),
        x=x,
        events=np.zeros((2, 0, len(D.EVENT_COLUMNS)), np.int8),
        value=np.column_stack([[3.0, 2.0, 1.0, -2.0], zero, zero, [3.0, -1.0, 0.0, -2.0]]),
        filled=np.column_stack([np.ones(4), zero, zero, [1.0, 1.0, 0.0, 1.0]]),
        scale=np.ones(4),
    )
    guess, share = np.array([[1.0, 0.5, -0.1, -3.0]]), np.array([[1.0, 1.0, 1.0, 1.0]])
    # two plain guesses to beat, each a value and a share filled: the average of all stocks, and of this stock
    s = study.measure(o, guess, share, "touch", usual=((0.0, 1.0), (1.0, 0.5)))
    assert s["posted"] == 0.5 and s["filled"] == 0.5
    assert s["queue"] == pytest.approx((3 - 1) / 4) and s["promise"] == pytest.approx((3 + 2) / 4)
    assert s["seeds"] == [pytest.approx(0.5)]
    assert s["says_filled"] == 1.0
    assert s["top"][study.SHARES.index(0.5)] == pytest.approx(0.5) and s["top"][-1] == pytest.approx(0.0)
    assert s["miss_usual"] == pytest.approx((9 + 1 + 0 + 4) / 4)
    assert s["miss_own"] == pytest.approx((4 + 4 + 1 + 9) / 4)
    assert s["miss"] == pytest.approx((4 + 2.25 + 0.01 + 1) / 4)
    # with 0.2 bps a share for resting, the third order is posted too: -0.1 + 0.2 > 0; it does not fill
    assert s["paid"]["posted"] == 0.75
    assert s["paid"]["queue"] == pytest.approx((3.2 - 0.8 + 0) / 4)
