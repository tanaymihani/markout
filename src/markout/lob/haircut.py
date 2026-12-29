"""What to take off the markout of a touch-fill backtest when there is no order-by-order data.

    markout in the queue = (1 - SLOPE) x touch markout - LEVEL x half-spread

Report 11 fitted the two numbers on half of NASDAQ's active stocks and five days, and tested them once, on the other half
and five later days: the median distance from the queue's markout fell from 0.27 to 0.07 half-spreads.

It is meant for the average over many resting orders in one stock: about a hundred shares at the best price, for up to a
minute, marked 0.1 to 60 seconds after the fill. It is not meant for single trades, nor for a rule that picked its moments
with touch fills, because that rule looks for the moments when touch fills are wrong. It is too kind where touch fills
claim a large gain, more than a fifth of the half-spread: on half of those stock-days the queue paid less than the range
says (`too_good`). With the depth at every price there is something better, `fills.simulate(..., "l2")`; with order ids,
`"fifo"`.
"""

from __future__ import annotations

from dataclasses import dataclass

# fitted by `markout.lob.exchange`; tests/test_lob_haircut.py compares them with reports/results/whole_exchange.json
LEVEL = 0.301  # half-spreads
SLOPE = 0.172  # of the touch markout
RANGE = (-0.137, 0.264)  # half-spreads around the formula's gap that hold nine in ten stock-days
KEPT = 0.84  # of the shares touch fills report, what the median stock keeps in the queue
TOO_GOOD = 0.2  # half-spreads: a touch markout above this is where the formula is too kind


@dataclass(frozen=True)
class InTheQueue:
    """The markout to expect from the same orders in the queue, bps, and where nine in ten stock-days lie."""

    markout: float
    low: float
    high: float
    too_good: bool  # touch fills claim so much that the queue paid less than `low` on half of such stock-days


def haircut(touch: float, half_spread: float) -> InTheQueue:
    """From the average markout of touch fills and the average half-spread, both in basis points."""
    if not half_spread > 0:
        raise ValueError("the half-spread must be above zero")
    best = (1 - SLOPE) * touch - LEVEL * half_spread
    low, high = best - RANGE[1] * half_spread, best - RANGE[0] * half_spread
    return InTheQueue(best, low, high, touch > TOO_GOOD * half_spread)
