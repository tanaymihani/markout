# Using Markout on your own data

The reports in this repository run on fixed datasets, but the tools underneath are
general: a queue-position fill simulator for any LOBSTER or NASDAQ ITCH day, statistics that correct a
backtest for the search behind it, Kelly sizing, and Black–Scholes with a hedging
simulator. This page shows each one from the shell and from Python.

Every Python block below runs in the test suite (`tests/test_usage.py`), top to bottom in
one session, so the examples cannot drift away from the code. The full reference for each
module is at [tanaymihani.github.io/markout/api](https://tanaymihani.github.io/markout/api/).

## Install

```bash
git clone https://github.com/tanaymihani/markout && cd markout
python3.11 -m venv .venv && .venv/bin/pip install -e ".[dev,research]"
make cpp          # optional: the C++ fill engine, bit-identical to Python and much faster
.venv/bin/markout status
```

Python 3.11 or newer. Without `make cpp` everything runs on the pure-Python engine.

The toolkit on its own (the evaluation tools, the LOBSTER and ITCH readers, the fill simulator
and this command line) needs only numpy, pandas, polars, pyarrow, scipy and arch. `pip install .`
installs just that, and compiles the C++ engine if a C++17 compiler is around; the `research`
extra adds what the studies need (LightGBM, scikit-learn, statsmodels, matplotlib). Outside a
clone, data and results go to `$MARKOUT_HOME`, or the current directory.
`make install-locked` installs the exact versions CI uses (`requirements.lock`).

## From the shell

**Fills and markouts for a LOBSTER day.** Give it the two files LOBSTER delivers (any
ticker, date or depth). Every 5 seconds it places a buy at the bid and a sell at the ask,
lets each rest for up to 60 seconds, and replays the day under three fill models:

```console
$ markout fills AAPL_2012-06-21_34200000_57600000_message_10.csv AAPL_2012-06-21_34200000_57600000_orderbook_10.csv
$ markout fills --ticker INTC        # a bundled sample day, after `make lobster`
INTC: 624,040 messages, 10 levels; 9,074 orders (both sides every 5 s, 100 shares, resting up to 60 s)
markouts in ticks, quantity-weighted over filled orders; 'random' = an instant fill at the decision time
model     P(fill)    mk 1s   mk 10s   mk 60s  random 10s
touch       0.677   +0.191   +0.089   -0.055      +0.504
fifo        0.478   -0.351   -0.443   -0.669      +0.504
through     0.446   -0.490   -0.559   -0.796      +0.504
```

*touch* counts an order as filled when anything trades at its price, *fifo* when the
displayed queue ahead of it has been used up, and *through* only when the price trades
through it. On INTC, where queues are long, the touch backtest says a resting bid earns
money and the queue says it loses. `--every`, `--wait`, `--size`, `--start`, `--end` and
`--models` change the experiment; `--out rows.csv` keeps one row per order; `--json`
prints machine-readable output.

**What is a touch-fill markout worth?** If your backtest fills resting orders at the touch and
you have no order book to replay, take this off (report 11 fitted it on half of NASDAQ's active
stocks and tested it on the other half):

```console
$ markout haircut --touch 0.5 --half-spread 3
touch fills report (bps)       0.5
in the queue, about (bps)      -0.489
nine in ten stock-days         -1.28 to -0.078
shares that still fill, about  84%
Averages over many orders in one stock, before fees and rebates. How it was tested: report 11.
```

Both inputs are averages for one stock in basis points: the markout after the fill, and half the
quoted spread. It is not meant for single trades, nor for a rule that picked its moments with
touch fills, because such a rule looks for the moments when touch fills are wrong. It is also too
kind where touch fills claim a large gain, more than a fifth of the half-spread, and prints a
warning there. [Lab 3 on the site](https://tanaymihani.github.io/markout/#lab-stocks) does the same
arithmetic and shows how 1,903 stocks compare with it.

**Every stock of the exchange at once.** `python -m markout.lob.exchange --simulate FILE` rests
the same orders in all stocks of a raw NASDAQ ITCH day (`make itch` fetches ten) in one pass of
about a minute, and writes one row per stock to `data/processed/exchange/`. It needs the C++
extension. From Python:

```console
>>> from pathlib import Path
>>> from markout.lob import itch, market
>>> run = market.run(itch.feed(Path("data/raw/itch/01302019.NASDAQ_ITCH50.gz")))
>>> columns = ["orders", "p_fill_touch", "p_fill_fifo", "mk_10_touch_bps", "mk_10_fifo_bps"]
>>> run.stocks.set_index("symbol").loc[["INTC", "SPY", "SIRI"], columns].round(3)
        orders  p_fill_touch  p_fill_fifo  mk_10_touch_bps  mk_10_fifo_bps
symbol
INTC      9074         0.787        0.748           -0.395          -0.634
SPY       9074         0.896        0.880           -0.101          -0.160
SIRI      9074         0.310        0.212            1.821          -3.223
```

`market.Plan` changes when orders are placed, their size and how long they rest, and
`trace=["INTC"]` returns the orders of a stock one by one.

**Two jobs of a trading desk.** `execution` works an order to buy and one to sell in every stock each
minute, with any tactics you name, and says what a share cost against the mid at the start. Here
are four ways to get 100 shares within 60 seconds, in basis points and with fills in the real queue:

```console
>>> import pandas as pd
>>> from markout.lob import execution
>>> day = Path("data/raw/itch/01302019.NASDAQ_ITCH50.gz")
>>> ways = (execution.Tactic(), execution.Tactic(wait=60), execution.Tactic(wait=60, peg=True),
...         execution.Tactic(wait=60, peg=True, back=False, lag=0.005))
>>> run = execution.run(itch.feed(day), execution.Work(tactics=ways), only=["F", "KO"])
>>> pd.DataFrame(1e4 * run.average()[:, :, 1], run.stocks["symbol"], map(str, ways)).round(2)
        cross  post 60  peg 60  chase 60 lag 5 ms
symbol
F        5.82     5.75    5.58               5.70
KO       1.09     0.97    0.77               0.88
```

*cross* takes the other side at once and *post* rests at the best price; whatever is left after 60
seconds crosses. *peg* follows the best price of everybody else both ways, as an exchange's pegged
order does. *chase* goes after the price when it runs away but never steps back (`back=False`), here 5 ms
late (`lag`). In these two busy stocks *peg* is the cheapest, in most others it is *chase* (report 12). `thin` and `tight` make an order cross earlier. The last axis of `run.average()` is the
fill model, in the order of `fills.ALL_MODELS`.

`maker` keeps an order on both sides of every stock all day and says what is left in dollars, after a
rebate and a fee in cents a share:

```console
>>> from markout.lob import maker
>>> from markout.lob.fills import ALL_MODELS
>>> shift = maker.run(itch.feed(day), maker.Shift(), only=["F", "KO"])
>>> pd.DataFrame(shift.net(rebate=0.20, fee=0.30)[:, 0], shift.stocks["symbol"], ALL_MODELS).round(2)
        touch   fifo  through     l2
symbol
F        52.9 -16.10   -16.50  41.07
KO       89.1 -48.01  -218.69 -92.04
```

Leave `only` out for every stock of the exchange. Report 12 compares such tactics and policies on ten
days (`make trading-desks`).

**Asking from another program.** `markout mcp` serves the simulator over the
[Model Context Protocol](https://modelcontextprotocol.io) on standard input and output. It needs
one more package, `pip install -e ".[mcp]"`, and the client starts it:

```json
{"mcpServers": {"markout": {"command": "/path/to/.venv/bin/markout", "args": ["mcp"]}}}
```

An installed package looks for `data/` in `$MARKOUT_HOME`; a clone finds its own.

| Tool | What it answers |
|---|---|
| `markout_about` | the four fill models, how often each was right about real orders, what the numbers mean |
| `markout_list_days` | the stocks and days on this computer |
| `markout_list_columns` | what a rule can use, with ranges for one stock and day |
| `markout_test_rule` | what the orders of a rule earned under all four fill models, with intervals |
| `markout_follow_orders` | what became of single orders: shares in front, fills, why it ended, markouts |
| `markout_haircut` | the correction above, for stocks whose order book is not here |
| `markout_check_sharpe` | the Deflated Sharpe Ratio of a series of returns |

A rule is a line such as `imbalance > 0.5 and spread_ticks <= 2`. It is parsed, never executed,
and sees only what was known when the order was placed. Every answer to a rule says how many
results the server has shown since it started, because the best of many worthless ones looks good.
The server writes nothing, opens no connection and accepts no path.

The same questions work from Python. Here is a rule for SIRI that a touch-fill backtest would
recommend, on ten days: rest an order when the trades of the last ten seconds went its way.

```console
>>> from markout.lob import explore
>>> days = [x["day"] for x in explore.stock_days() if x["stock"] == "SIRI"]
>>> print(explore.look("SIRI", days, rule="trades_10s > 0")["reading"])
In the queue an order earned -0.2330 bps on average (a loss), before fees and rebates. Filled at the touch it would seem to earn +0.2251 (a gain), with 35% of its fills made up.
```

**Is a backtest's Sharpe real?** Pass a CSV or Parquet file of per-period PnL and say how
many variants you tried, and how much their (per-period) Sharpe ratios varied; together
they set how high the best one could get by luck alone. Here `pnl.csv` is the best of 50
variants that have no skill at all (the Python example below builds the same files):

```console
$ markout sharpe pnl.csv --column pnl --trials 50 --sr-var 0.0009
observations                              750
Sharpe, annualized (x sqrt 252)           1.185
95% CI (stationary bootstrap)             [0.06376, 2.308]
skew / kurtosis                           0.06858 / 3.015
P(true Sharpe > 0), PSR                   0.9795
trials searched                           50
best Sharpe expected by luck, annualized  1.084
Deflated Sharpe (P > luck)                0.5688
```

Taken alone, the winner looks like skill: the interval excludes zero and PSR is 0.98.
Against 50 tries it does not. `--trial-sharpes FILE` takes the per-period Sharpe of every
trial instead of `--trials`/`--sr-var`.

**Probability of backtest overfitting.** One row per period, one column per variant:

```console
$ markout pbo trials.csv --index date --blocks 10
strategies x periods                           50 x 750
CSCV splits                                    252
PBO: P(in-sample winner below the OOS median)  0.5675
P(in-sample winner loses out of sample)        0.5159
OOS vs IS performance slope                    -0.7105
most often selected                            v18 (24%), v23 (17%), v39 (10%), v33 (9%), v47 (6%)
```

**Kelly for a binary contract.** Your probability, the YES price, a fraction:

```console
$ markout kelly --p 0.62 --price 0.55 --fraction 0.5 --bankroll 10000
buy                              YES at 0.55
full Kelly, share of wealth      0.1556
0.5 x Kelly                      0.07778
expected profit per unit staked  0.1273
expected log growth per bet      0.007482
stake out of 10000               777.8
```

## From Python

### Replaying hypothetical orders against an order book

A LOBSTER day is a `Day`: the message file and the book after each message, as NumPy
arrays. Prices are integers in dollars × 10⁴, so one cent is 100. Real files come in with
`lobster.read_csv(message_csv, orderbook_csv)`. To keep this page self-contained, the
examples use a random but valid event stream from the synthetic exchange the tests use:

```python
import numpy as np

from markout.lob import lobster
from markout.lob.synthetic import random_stream

messages, book = random_stream(np.random.default_rng(0), n_events=5000, levels=5)
day = lobster.Day("DEMO", messages, book)  # real data: lobster.read_csv(message_csv, orderbook_csv)
assert len(day) == len(day.book) and day.book.levels == 5
```

Orders are a struct of arrays: the message after which each one is placed, its side,
limit price, size and how long it may rest. `simulate` returns one row per order:

```python
from markout.lob.fills import Orders, simulate

i = np.array([500, 1500, 2500])
side = np.array([1, 1, -1])  # buy, buy, sell
price = np.where(side > 0, book.bid_price[i, 0], book.ask_price[i, 0])  # join the best quote
orders = Orders.make(place_idx=i, side=side, price=price, size=100, max_wait=60.0)

touch = simulate(day.messages, day.book, orders, model="touch")
fifo = simulate(day.messages, day.book, orders, model="fifo")
assert (touch.filled_qty >= fifo.filled_qty).all()  # FIFO is never more generous than touch
print(fifo.queue_ahead, fifo.filled_qty, fifo.end_reason)  # shares ahead at placement, fills, why it ended
```

An order can fill in pieces, because a trade past your price only brings so many shares.
`fifo.part_order`, `fifo.part_qty` and `fifo.part_idx` list every piece with the message that
caused it. Touch fills always take the whole order.

`engine="cpp"` forces the C++ engine and `engine="python"` the reference one; the default
uses C++ when it is built. The tests check that the two agree bit for bit on randomized
streams.

Most feeds have no order ids, only the size at each price and the trades (L2). The `l2` model
works from those. When size leaves without a trade it has to guess whether the order that left
stood in front of you. By default it splits the shares pro rata; `match_cancels` makes a better
guess from the size and the age of every earlier addition:

```python
from markout.lob.l2 import match_cancels

prorata = simulate(day.messages, day.book, orders, model="l2")
guess = match_cancels(day.messages, day.book)  # which addition each cancel most plausibly undid
matched = simulate(day.messages, day.book, orders, model="l2", cancels=guess)
print(prorata.filled_qty, matched.filled_qty, fifo.filled_qty)
```

Neither reads `order_id`, so to run them on your own L2 feed set it to zero and write one message
per update: type 1 for size that joins, 3 for size that leaves without a trade, 4 for a trade. If
the order is really yours and part of the feed, pass `in_feed=True` to `Orders.make` with the
message just before your own submission as `place_idx`; the model then knows that your order is
still resting. Report 09 measures all of this against real orders.

The experiment behind `markout fills` is three calls: sample decisions on a grid, replay
them under each model, and summarize the markouts (the mid-price move after each fill, in
ticks, positive when it favours you):

```python
from markout.lob.markouts import order_markouts, sample_orders, summarize_markouts

sample = sample_orders(day, every=2.0, max_wait=30.0, size=100, session=(messages.time[0], messages.time[-1]))
per_order = order_markouts(day, sample)  # one row per order and fill model
for row in summarize_markouts(per_order):
    print(row["model"], round(row["p_fill"], 3), round(row["mk_10"], 3))
```

On a random stream the markouts mean nothing; on real data they are report 02.

To train your own model on such orders, `markout.learn.data.build(day)` returns every possible
order of a full trading day with its inputs and, for each fill model, its filled share and what
it was worth. Report 10 shows why the choice of fill model matters: learn from `"fifo"`, or from
`"l2"` when your feed has no order ids, not from `"touch"`. The network of that report needs the
`nn` extra (PyTorch); everything else works without it.

When all you have is the result of a touch-fill backtest, `haircut` estimates what the queue would
have left of it, in basis points, with the range that held nine in ten stock-days:

```python
from markout.lob.haircut import haircut

q = haircut(touch=0.5, half_spread=3.0)
print(round(q.markout, 2), round(q.low, 2), round(q.high, 2))
```

### Correcting a backtest for the search behind it

Fifty variants of a strategy with no skill at all, and we keep the best one, as any
search would:

```python
import pandas as pd

from markout.evaluation import deflated_sharpe, pbo, sharpe, sharpe_ci

rng = np.random.default_rng(42)
days = pd.bdate_range("2022-01-03", periods=750)
trials = pd.DataFrame(rng.normal(0, 0.01, (750, 50)), index=days, columns=[f"v{i}" for i in range(50)])
best = trials.mean().idxmax()
r = trials[best]

ci = sharpe_ci(r, seed=0)  # stationary bootstrap, block length chosen from the data
d = deflated_sharpe(r, trial_srs=[sharpe(trials[c]) for c in trials])
print(f"Sharpe {sharpe(r) * 252**0.5:.2f} a year, CI [{ci['lo'] * 252**0.5:.2f}, {ci['hi'] * 252**0.5:.2f}]")
print(f"PSR {d['psr_0']:.2f}, deflated {d['dsr']:.2f}")
assert ci["lo"] > 0 and d["psr_0"] > 0.95  # taken alone, it looks like skill
assert d["dsr"] < 0.95  # against 50 tries, it does not
```

Everything in `markout.evaluation` is per period: Sharpe ratios are never annualized
inside, and kurtosis is the plain fourth moment (3 for a normal). Multiply by √252 only
for display.

PBO asks the same question without a model: split the history into blocks, pick the
in-sample winner on every half of them, and see how often it lands below the median out
of sample:

```python
res = pbo(trials, n_blocks=10)
print(round(res["pbo"], 2), round(res["prob_oos_loss"], 2))
assert 0.3 < res["pbo"] < 0.8  # a coin flip, as it should be for pure noise
```

To make the trial count honest, log every variant, including the ones you throw away.
The registry stores each trial's config, metrics, daily PnL and git commit, and
`effective_n` merges near-duplicates (PnL correlation above 0.9) before they reach DSR:

```python
from markout.evaluation import Registry

reg = Registry(path="trials.jsonl", repo_dir=".")
for c in trials:
    reg.log({"variant": c}, {"sharpe": sharpe(trials[c])}, trials[c])
d = deflated_sharpe(r, trial_srs=reg.trial_sharpes(), n_trials=reg.effective_n())
assert reg.n_trials() == 50 and d["dsr"] < 0.95
```

A holdout is out of sample only the first time you look. `HoldoutGuard` opens it once
and refuses after that (unless forced, which is logged):

```python
from markout.evaluation import HoldoutAlreadyUsed, HoldoutGuard

guard = HoldoutGuard(lock_path="holdout.lock", audit_path="holdout_audit.jsonl", repo_dir=".")
guard.run(lambda: {"sharpe": 0.4}, config={"variant": best})
try:
    guard.run(lambda: {"sharpe": 0.9}, config={"variant": best})
except HoldoutAlreadyUsed:
    print("refused; holdout opened", guard.accessed_count(), "time")
```

### Sizing

```python
from markout.decision import kelly

side, f = kelly.best_side(p=0.62, q=0.55)  # belief 62%, YES costs 0.55
g_full = kelly.growth_rate(f, 0.62, 0.55, side)
g_double = kelly.growth_rate(2 * f, 0.62, 0.55, side)
assert side == "YES" and g_full > 0 > g_double  # twice Kelly already loses money in log terms
```

`kelly.fractional`, `kelly.kelly_continuous` (μ/σ²) and `markout.vol.strategy.kelly_exact`
(the growth-optimal size on an empirical PnL series, with ruin) cover the other cases.

### Options

```python
from markout.options import bs, hedging

S, K, T, rate, div, vol = 100.0, 105.0, 30 / 365, 0.04, 0.01, 0.22
c = bs.price(S, K, T, rate, div, vol, kind="call")
g = bs.greeks(S, K, T, rate, div, vol, kind="call")
assert abs(bs.implied_vol(float(c), S, K, T, rate, div, kind="call") - vol) < 1e-6
print({k: round(float(v), 4) for k, v in g.items()})

cfg = hedging.HedgeConfig(sigma_imp=0.20, sigma_real=0.20, n_paths=2000, days=21)
runs = hedging.simulate(cfg, intervals=[1, 6, 78])  # rebalance every 5 min, 30 min, 1 day
spread = [hedging.summarize(runs[h])["std"] for h in (1, 6, 78)]
assert spread[0] < spread[1] < spread[2]  # hedging less often costs less and risks more
```

## The desk

[tanaymihani.github.io/markout/desk](https://tanaymihani.github.io/markout/desk/) runs the
Predictions Cup desk in your browser, on fictional markets and paper money. Locally,
`python -m markout.cup serve --paper` runs it on a paper contest at http://127.0.0.1:8765, and
`python -m markout.cup public` (or `docker run -p 7860:7860 markout-desk`) serves the
server version, which gives every visitor a private sandbox.
[ARCHITECTURE.md](ARCHITECTURE.md) explains how both are put together, and
[deploy/README.md](deploy/README.md) how the hosted one is deployed.
