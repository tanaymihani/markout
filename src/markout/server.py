"""The fill simulator as a local tool server, for any client that speaks the Model Context Protocol (MCP).

    pip install "markout-lob[mcp]"      # in a clone: pip install -e ".[mcp]"
    markout mcp                         # speaks MCP on its standard input and output; the client starts it

A client's configuration names that command, for example

    {"mcpServers": {"markout": {"command": "markout", "args": ["mcp"], "env": {"MARKOUT_HOME": "/folder/with/data"}}}}

MARKOUT_HOME is the folder that holds data/; an installed clone finds its own without it.

The tools answer one question in several ways: what would these resting orders have earned? Every answer says which fill
model it rests on and how often that model was right about real orders, and counts the results looked at so far.
Nothing here writes a file, opens a connection or accepts a path. Stocks and days are looked up in the list of what is
on this disk, and rules are parsed, not executed (`markout.lob.rules`).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Annotated, Any, Literal, TypeVar

import anyio
import numpy as np
from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

from markout import __version__
from markout.evaluation import bootstrap, dsr
from markout.lob import explore
from markout.lob.haircut import KEPT, haircut

server = MCPServer(
    "markout_mcp",
    title="Markout",
    version=__version__,
    instructions=(
        "What resting orders would have earned on recorded days of the order book. Judge a rule by the fill model "
        "called queue: it follows the order's place in the line and was right about 97% of real trades. The model called "
        "touch is what most backtests assume; it reports fills that never happened, so a rule that only works there does "
        "not work. Call markout_about first."
    ),
)
LOOK = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)
Stock = Annotated[str, Field(description="Ticker symbol, e.g. INTC", pattern=r"^[A-Za-z.]{1,8}$")]
Day = Annotated[str, Field(description="A day from markout_list_days, e.g. 2019-01-30", pattern=r"^\d{4}-\d\d-\d\d$")]
T = TypeVar("T")

one_at_a_time = anyio.CapacityLimiter(1)  # reading a day takes up to a gigabyte for a few seconds
shown: dict[tuple, int] = {}  # question -> how many results it showed, since the server started


async def _run(f: Callable[..., T], *args: Any) -> T:
    """Off the event loop, so that the server keeps answering; a mistake in the question becomes a readable error."""
    try:
        return await anyio.to_thread.run_sync(lambda: f(*args), limiter=one_at_a_time)
    except ValueError as e:
        raise ToolError(str(e)) from None


@server.tool(name="markout_about", title="How to read the answers", annotations=LOOK)
def about() -> dict[str, Any]:
    """What the simulator does, the four fill models and how often each was right about real orders, and what the numbers mean."""
    return {
        "orders": "100 shares at the best bid and at the best ask every 5 seconds from 9:35 to 15:53:50, each resting for up to "
        "60 seconds. A rule picks some of them; it sees only what was known when the order was placed.",
        "fill_models": {
            name: {
                "rule": m.rule,
                "real_trades_it_gets_right": m.right,
                "share_of_its_fills_that_never_happened": m.invented,
            }
            for name, m in explore.FILL_MODELS.items()
        },
        "how_that_was_checked": "on 1.2 million real orders of ten stocks and ten days, whose fate is on record (report 09)",
        "numbers": {
            "markout_per_filled_share_bps": "mid price after 1, 10 or 60 seconds against the fill price, in basis points, positive "
            "if the trade gained",
            "fill_rate": "share of the orders of which at least one share traded",
            "earned_per_order_bps": "the 10-second markout times the filled share of the order, averaged over all orders "
            "placed; an unfilled order counts as 0",
            "interval": "low and high enclose the average with 95% confidence; with three days or more a day counts as one "
            "observation",
        },
        "not_included": "fees and rebates, the effect of the order on others, hidden orders in front of it",
        "trying_many_rules": "the best of many worthless rules looks good. Keep days aside, and check a rule on them once.",
    }


@server.tool(name="markout_list_days", title="Which stocks and days there are", annotations=LOOK)
async def list_days(
    stock: Annotated[str | None, Field(description="Only this ticker symbol", pattern=r"^[A-Za-z.]{1,8}$")] = None,
    limit: Annotated[int, Field(ge=1, le=1000)] = 500,
    offset: Annotated[int, Field(ge=0)] = 0,
) -> dict[str, Any]:
    """The recorded days on this computer: {"days": {stock: [day, ...]}, "total": n, "next_offset": where to go on, or null}."""
    rows = await _run(explore.stock_days)
    if stock is not None:
        rows = [r for r in rows if r["stock"] == stock.upper()]
    page: dict[str, list[str]] = {}
    for r in sorted(rows, key=lambda r: (r["stock"], r["day"]))[offset : offset + limit]:
        page.setdefault(r["stock"], []).append(r["day"])
    return {"days": page, "total": len(rows), "next_offset": offset + limit if offset + limit < len(rows) else None}


@server.tool(name="markout_list_columns", title="What a rule can use", annotations=LOOK)
async def list_columns(stock: Stock, day: Day) -> dict[str, Any]:
    """Every column a rule can use, with its meaning and its range (5, 25, 50, 75 and 95% quantiles) for one stock and day.

    All columns are told from the side of the order, so one rule serves buys and sells."""
    return {
        "stock": stock.upper(),
        "day": day,
        "columns": await _run(explore.column_ranges, stock, day),
        "rules": "comparisons joined with and, or, not; + - * /, abs(x), min(x, y), max(x, y)",
        "example": "imbalance > 0.5 and spread_ticks <= 2",
    }


@server.tool(name="markout_test_rule", title="What the orders of a rule earned", annotations=LOOK)
async def test_rule(
    ctx: Context,
    stock: Stock,
    days: Annotated[
        list[Day], Field(description="1 to 10 days; from 3 on, the interval covers how days differ", max_length=10)
    ],
    rule: Annotated[
        str,
        Field(
            description="Which orders to place, e.g. imbalance > 0.5 and spread_ticks <= 2. Empty: all", max_length=1000
        ),
    ] = "",
    split_by: Annotated[
        str | None, Field(description="Also show the result by groups of this column, of about equal size")
    ] = None,
    groups: Annotated[int, Field(description="How many groups", ge=2, le=10)] = 5,
) -> dict[str, Any]:
    """What the orders picked by a rule would have earned, under each of the four fill models.

    Returns the number of orders, and for each model the fill rate, the average earned per order (bps, with a 95% interval)
    and the markout per filled share after 1, 10 and 60 seconds; a sentence that reads the result; and how many different
    results, groups included, this server has shown since it started. The first question about a day takes a few seconds."""
    picked = await _run(explore.check, stock, days)
    for k, day in enumerate(picked[1]):
        await ctx.report_progress(k, len(days), f"reading {picked[0]} on {day}")
        await _run(explore.grid, picked[0], day)
    answer = await _run(explore.look, stock, days, rule, split_by, groups)
    asked = (picked[0], rule.replace(" ", ""))
    shown[asked] = 1
    if parts := answer.get("groups"):
        shown[(*asked, split_by, groups)] = len(parts)
    n = sum(shown.values())
    return answer | {
        "results_shown_since_the_start": n,
        "note": f"The best of {n} worthless results is expected to lie about {dsr.expected_max_sr(1.0, n):.1f} standard errors "
        "above zero. The count starts again with the server."
        if n >= 5
        else None,
    }


class OrderToFollow(BaseModel):
    time: Annotated[
        str,
        Field(
            description="When it arrives: HH:MM:SS, with decimals if needed", pattern=r"^\d\d:\d\d:\d\d(\.\d{1,9})?$"
        ),
    ]
    side: Literal["buy", "sell"]
    price: Annotated[
        float | None,
        Field(description="Limit price in dollars; the best price on its side if left out", gt=0, lt=200_000),
    ] = None
    shares: Annotated[int, Field(ge=1, le=100_000)] = 100
    wait_seconds: Annotated[float, Field(description="How long it rests", gt=0, le=23_400)] = 60.0


@server.tool(name="markout_follow_orders", title="What becomes of single orders", annotations=LOOK)
async def follow_orders(
    stock: Stock, day: Day, orders: Annotated[list[OrderToFollow], Field(min_length=1, max_length=100)]
) -> dict[str, Any]:
    """Follow single resting orders through a recorded day: how many shares were in front, whether and when each fills in
    the queue and under touch fills, why it ended, and its markout after 1, 10 and 60 seconds (bps of its price)."""

    def seconds(t: str) -> float:
        h, m, s = t.split(":")
        return 3600 * int(h) + 60 * int(m) + float(s)

    asked = [
        explore.Order(seconds(o.time), 1 if o.side == "buy" else -1, o.price, o.shares, o.wait_seconds) for o in orders
    ]
    return {
        "stock": stock.upper(),
        "day": day,
        "orders": await _run(explore.follow, stock, day, asked),
        "ended": explore.ENDED,
    }


@server.tool(name="markout_haircut", title="What a touch-fill markout is worth in the queue", annotations=LOOK)
async def correct_touch(
    touch_markout_bps: Annotated[
        float,
        Field(
            description="Average markout of the touch fills in one stock, in basis points, 0.1 to 60 seconds after the fill",
            ge=-1e4,
            le=1e4,
        ),
    ],
    half_spread_bps: Annotated[
        float, Field(description="Half of the stock's average quoted spread, in basis points", gt=0, le=1e4)
    ],
) -> dict[str, Any]:
    """Correct the result of a backtest that fills resting orders at the touch, for a stock whose order book is not here.

    It is for orders placed at all times of the day, not for a rule that picked its moments with touch fills: that rule's
    fills are worse than this. Returns the average markout to expect in the queue, the range that held nine in ten
    stock-days, and a warning where the correction is known to be too kind."""
    q = haircut(touch_markout_bps, half_spread_bps)
    return {
        "queue_markout_bps": round(q.markout, 4),
        "nine_in_ten_stock_days_bps": [round(q.low, 4), round(q.high, 4)],
        "share_of_the_filled_shares_that_remains": KEPT,
        "basis": "fitted on half of NASDAQ's active stocks and five days, tested once on the other half and five later days: "
        "the median error fell from 0.27 to 0.07 half-spreads (report 11)",
        "not_for": "single trades, or a rule that picked its moments with touch fills",
        "warning": "Touch fills claim more than a fifth of the half-spread here. On half of such stock-days the queue paid less "
        "than this range, and where the corrected markout was still a gain, the queue lost in most cases."
        if q.too_good
        else None,
    }


@server.tool(name="markout_check_sharpe", title="Is a Sharpe ratio more than luck?", annotations=LOOK)
async def check_sharpe(
    returns: Annotated[
        list[float], Field(description="One return per period, in time order", min_length=20, max_length=5000)
    ],
    tried_rules: Annotated[
        int, Field(description="How many variants were tried before this one was picked", ge=1, le=1_000_000)
    ],
    periods_a_year: Annotated[float, Field(description="252 for daily returns", gt=0)] = 252.0,
) -> dict[str, Any]:
    """The Deflated Sharpe Ratio: the probability that a strategy beats the best of `tried_rules` worthless ones.

    Also returns the annualized Sharpe ratio with a 95% interval and the Sharpe ratio luck alone would reach. Both the
    probability and the interval take the periods as independent; a note says so when they are not. Count every variant you
    looked at in `tried_rules`, or the answer flatters."""

    def work() -> dict[str, Any]:
        r = np.asarray(returns, dtype=float)
        if not np.isfinite(r).all() or r.min() == r.max():
            raise ValueError("the returns must be finite numbers that are not all equal")
        d = dsr.deflated_sharpe(r, var_sr=1 / (len(r) - 1), n_trials=tried_rules)
        se, year = dsr.sharpe_se(d["sr"], len(r), d["skew"], d["kurt"]), math.sqrt(periods_a_year)
        blocks = bootstrap.sharpe_ci(r, n_boot=2000, seed=0)  # resamples stretches of neighboring periods
        return {
            "sharpe_a_year": round(d["sr"] * year, 3),
            "interval_95": [round((d["sr"] + k * 1.96 * se) * year, 3) for k in (-1, 1)],
            "sharpe_a_year_luck_would_reach": round(d["sr_star"] * year, 3),
            "probability_better_than_luck": round(d["dsr"], 4),
            "periods": len(r),
            "tried_rules": tried_rules,
            "note": f"Neighboring periods seem to depend on each other. A bootstrap that allows for it gives an interval of "
            f"{blocks['lo'] * year:.2f} to {blocks['hi'] * year:.2f}; the probability does not allow for it."
            if not 0.7 < blocks["se"] / se < 1.2  # independent returns are outside in about one case in a hundred
            else None,
        }

    return await _run(work)


def main() -> int:
    server.run()  # standard input and output
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
