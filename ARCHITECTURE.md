# Architecture

Markout is a research codebase with three products built on top of it: the `markout`
command, a static site, and a trading desk that runs locally or hosted. This page explains
how the parts fit together, the decisions behind them, and how each is tested. For how to
*use* the tools, see [USAGE.md](USAGE.md).

## The pipeline: every number comes from code

```mermaid
flowchart LR
    subgraph inputs [Data, never committed]
        K[Kaggle: Optiver auction]
        L[LOBSTER sample days]
        N[NASDAQ ITCH 5.0 sample days]
        Y[Yahoo: S&P 500, VIX]
    end
    K & L & Y -->|scripts/, make data| P[data/processed/*.parquet]
    N -->|markout.lob.itch| P
    P --> R[research packages<br/>auction, lob, options, vol, games, decision]
    R -->|results.save| J[reports/results/*.json]
    R --> F[reports/figures/*.png]
    J --> M[reports/*.md]
    J -->|markout.readme| RM[README.md]
    J -->|markout.site| S[docs/index.html]
    S --> GH[GitHub Pages]
```

Raw data stays on the machine that downloaded it (Kaggle's and LOBSTER's terms), and the
download scripts verify what they fetch. Everything downstream is derived and committed:
each report writes a JSON results file, and the Markdown reports, the README and the site
are rendered from those files, never typed by hand. So a clone without any data can still
rebuild the README and the site, and `tests/test_docs.py` fails if the committed page
differs from what the generator builds.

Results files round floats to 12 significant digits, because multithreaded sums differ in
the last bits from run to run and committed files should only change when a result does.

## Research packages

| Package | What it holds |
|---|---|
| `markout.auction` | Optiver closing-auction data: audit, leakage-safe features, walk-forward models (report 01) |
| `markout.backtest` | Costs, the trading rule, sizing and daily PnL for the auction strategy |
| `markout.lob` | LOBSTER loader and ITCH 5.0 converter, order-flow imbalance, the queue-position fill simulator, markouts, post-or-cross (report 02), many days, L2 and latency (reports 07-08), the check against real orders (report 09), every stock at once and the correction for touch fills (report 11) |
| `markout.learn` | Models that decide when to post, trained on the fills of four simulators: inputs and labels, a table, LightGBM, a PyTorch network (report 10) |
| `markout.games` | Glosten–Milgrom, Kyle, a market-making tournament, Kuhn poker CFR, a card game (report 03) |
| `markout.options` | Black–Scholes, delta-hedging simulation, the SPY smile (report 04) |
| `markout.decision` | Calibration, value of information, Kelly, the contest study, the decision journal (report 05) |
| `markout.vol` | Variance risk premium, HAR forecast, sizing with ruin, hedged straddles (report 06) |
| `markout.evaluation` | Trial registry, Deflated Sharpe, PBO, block bootstrap, holdout guard, Diebold–Mariano |
| `markout.replications` | Published results next to the numbers this code gets (the README's replications table) |
| `markout.server` | The fill simulator as a local tool server (`markout mcp`) |

`markout.evaluation` is the part every study leans on. The registry logs every variant
tried (config, metrics, daily PnL, git commit), so the Deflated Sharpe and PBO count the
whole search, and `HoldoutGuard` lets the sealed test period be opened exactly once,
atomically, with an audit trail.

## From the NASDAQ feed to a LOBSTER day

The LOBSTER sample is one day of 2012. For more, `markout.lob.itch` reads NASDAQ's own
TotalView-ITCH 5.0 sample days: every message the exchange sent that day, for every stock
(270-460 million a day). It streams the gzipped file once (gzip decompresses in its own
process; the parser walks the length-prefixed messages and unpacks only the ones for the
stocks asked for), rebuilds each book from the first add of the day, and writes what LOBSTER
would: one row per regular-session event that changes the ten visible levels or prints a
trade, with the book after it. Memory stays near 450 MB because rows go to Parquet in
batches. A day takes two to three and a half minutes on a laptop, and half a minute to a minute
with the C++ feed handler described below, which writes the same rows.

Two checks make it trustworthy. Every execution, cancel, delete and replace must name an
order added earlier that day (books start empty every morning), and the count of those that
don't is part of each day's stats; `--audit` runs the same check over every stock in the
file. And the books it writes go through the same replay check as the LOBSTER sample: each
displayed size must change by exactly the size of each message. The tests write random
feeds as real ITCH bytes and require the converter to reproduce, row for row and level for
level, what the synthetic exchange shows for the same events, whatever the chunk boundaries.

LOBSTER's format has no word for one thing ITCH says. Some orders are shown one tick away from
the price they are ranked at, and message C gives the better price when they trade. The converter
writes such a trade at its real price (type 5, with the order's id), followed by the order leaving
its displayed level. The extra column `improved` marks that second row, so nothing is mistaken for
a cancel.

## The fill simulator: a Python reference and a C++ port

Report 02's question is whether a passive order would really have filled, so the
simulator is the code that most needs to be right. It exists twice:

- `markout.lob.fills.simulate_python` is the reference. It is written for clarity and
  checked against hand-built scenarios with known answers (`markout.lob.synthetic` is a
  small price-time-priority exchange that writes LOBSTER-format streams).
- `cpp/queue_sim.cpp` is a C++17 port with pybind11 bindings that take the NumPy arrays
  without copying and release the GIL while they run. It is compiled with
  `-ffp-contract=off` and no fast-math, so its floating-point results are identical, not
  merely close.
- `tests/test_cpp_equivalence.py` replays randomized but valid event streams (Hypothesis)
  through both and requires bit-for-bit equal output, field by field.

`simulate(engine="auto")` uses the C++ engine when it is built and falls back to Python,
so nothing depends on a compiler being present. A full LOBSTER day (600k messages, 9,000
orders, three models) takes about a second in C++.

There are four models: touch, FIFO and trade-through nest (each fills no more than the one
before), and `l2` sees only what an aggregated-depth backtest sees. A trade past our price
would have had to trade with us first, but only for the shares it came with, so it fills us
for those and the rest waits at the front of the line; touch fills the whole order, as the
backtests it stands for do. Every piece of a fill is recorded with its message (`part_order`,
`part_qty`, `part_idx`), and markouts start where each piece traded. `l2` never reads order
ids, so a cancel at our price shrinks the queue ahead and behind pro rata, by a power of the
position (`l2_power`), or according to a guess of which order left
(`cancels=match_cancels(...)`, from the size and age of the earlier additions, or
`match_sizes(...)`, the size-only rule of Firoozye and Treleaven;
`markout.lob.l2` and `cpp/match_cancels.cpp`, also bit-identical). Comparing pro rata with
FIFO, which knows where every cancel was, is report 08. Report 09 checks FIFO and every L2
setting against what happened to real orders. Latency is not an engine feature: it
moves each order's placement index and deadline (`sample_orders(latency=...)`), so both
engines handle it unchanged.

## Every stock at once

`cpp/itch.hpp` is a second, faster reader of the raw feed. It keeps the full book of every stock
in memory and hands each message to whatever sits on top of it: `cpp/itch_bindings.cpp` writes
LOBSTER rows for the stocks asked for, and `cpp/market.cpp` rests hypothetical orders in all of
them.

- Orders live in one open-addressing hash table. A deleted order's slot is closed by shifting its
  neighbours back, so the table never fills up with tombstones over a day of 270-460 million messages.
- A side of a book is one sorted vector of price levels, best price last. Nearly every change
  happens near the best price, so the last 16 levels are compared without a branch, and only
  deeper prices take a binary search.
- The next 12 messages are looked up ahead of time, so their orders are in the cache when their
  turn comes.

On messages already in memory the handler takes 65 ns each, about 15 million a second, on one
core of an M2 laptop; on whole days, with the machine doing other things as well, 80 to 100 ns.
Decompression runs in its own process, so the two overlap.

The simulator on top follows each order through the feed and never stores the day. A resting order
needs only the shares in front of it, so its state is a few numbers per fill model, and the
markouts of a fill wait in a queue until their time comes. That is what makes the
whole exchange possible: 80 to 100 million orders a day under four models, in one pass of 50 to
85 seconds and less than a gigabyte of memory.

It repeats the rules of `fills.py`, so there is a third implementation to keep honest.
`tests/test_lob_market.py` writes random streams as ITCH bytes, cuts them at random places and
requires every order to come out like the Python reference: same shares, same times, same
markouts. On the ten real days the ten stocks of report 07 were compared order by order with the
batch engine, and the comparison is stored with each day.

Two more simulators sit on the same reader, for the two jobs of report 12.

- `cpp/execution.cpp` works orders. Every minute an order to buy and one to sell start in every stock,
  and each is worked by all tactics of the plan at the same time. Tactics share the resting orders
  they have in common: one that stays where it is, and one for each way to follow the best price (both
  ways or only toward the market, and how late). So a tactic costs little more than the rule that says
  when it crosses the spread, and 77 of them run in one pass over the day.
- `cpp/maker.cpp` makes markets. Its orders depend on each other: a fill changes what the maker holds,
  and that decides what it quotes next. So every policy has its own orders, position and money under
  every fill model.

Both look at the best quotes only once every message with the same time stamp is in. A replaced order
leaves the book and comes back in one message, and a large order walks through the book in many, all with
one time stamp. In between, the book shows prices nobody could have acted on.

`tests/test_lob_execution.py` and `tests/test_lob_maker.py` hold both to Python versions that are built
on `simulate_python`, order by order and fill by fill.

Reading a file that somebody else wrote is where C++ goes wrong, so `make sanitize` (also a CI
job) runs `cpp/stress.cpp` under the address and undefined-behavior sanitizers. A random exchange
writes feeds that a second, slow book made of plain maps checks message by message, then the same
feeds are cut, shuffled and corrupted. A broken feed may only end in one kind of error.

## The tool server

`markout.server` is a thin layer over `markout.lob.explore`, which answers questions about the days
on disk: `look` for the orders a rule picks, `follow` for single orders. The server speaks the
Model Context Protocol on standard input and output, through the official Python SDK, and has no
other way in or out: no network, no writing, no paths as input. A stock and a day are looked up in the list
of what is on disk before a file name is built from them.

Rules arrive as text. `markout.lob.rules` parses them into a syntax tree and walks it, and only
column names, numbers, comparisons and a little arithmetic mean anything there. Nothing
is handed to `eval`, so the worst a rule can do is to be refused with a sentence that says why.

One day is read at a time, because reading one takes up to a gigabyte for a few seconds; the
answers are kept (about 1.5 MB per stock-day), so the next question about the same day is quick.

Whoever asks many questions finds something that looks good. So the server counts the results it
has shown, every group of a split included, and says how far above zero the best of that many
worthless ones is expected to lie. An interval that includes zero is called that in words, for the
queue and for touch fills.

## Learning when to post

`markout.learn.data` turns a stock-day into examples: one row for every order that could have
been posted, its inputs, and what the order was worth under each of four fill models. The
inputs are 37 hand-made features and the last 128 messages as they came. All of them are told
from the side of the order and scaled by averages of the last half hour, so one model serves
buys, sells and every stock, and nothing comes from a later moment. A test replaces every
message after a decision by nonsense and requires the inputs to stay the same.

The files of one fold's messages take half a gigabyte. They stay in main memory as 8-bit
integers, and only the batch being learned from goes to the GPU, so the network trains on a
laptop with 8 GB. LightGBM and PyTorch bring their own copies of OpenMP and must not share a
process on macOS, so `markout.learn.study --train` fits one kind of model per process and
saves its predictions; scoring reads those files and needs neither library.

## The desk

```mermaid
flowchart LR
    SRC[sources: Polymarket, Kalshi,<br/>Manifold, options, earnings] --> REF[References<br/>token index]
    REF --> MATCH[match: hard filters,<br/>then ranked suggestions]
    API[ContestAPI<br/>paper or live] --> BOT
    MATCH --> ENG[engine: log-odds pooling<br/>with the contest price]
    ENG --> PROP[proposals: band must clear the ask,<br/>Kelly sized to the book]
    PROP --> BOT[service.Bot]
    BOT --> RISK[risk: last look,<br/>kill switch]
    BOT --> J[(decision journal)]
    BOT --> WEB[web: local desk]
    BOT --> SBX[sandbox: one per visitor]
    SBX --> PUB[public: HTTP server]
    SBX --> BRW[browser: Pyodide in the tab]
```

Everything talks to the `ContestAPI` protocol (`cup/api.py`). The paper exchange
(`cup/paper.py`) implements it with latent "true" probabilities, drifting crowd prices
and resolutions, so the whole loop (refresh, estimate, propose, approve, order, resolve,
score) runs offline. The live contest needs one more class against the platform's API.

Three rules shape the bot:

1. **Nothing trades without a click.** The matcher only suggests mappings between a
   contest market and a reference; a human confirms each one, because matching is where
   things go silently wrong. Every approval gets a last look at a fresh book.
2. **Never treat a reference as the truth.** The contest's own price is one of the
   sources in the log-odds pool, so the estimate moves toward the references only as far
   as their weights justify (the optimizer's-curse correction).
3. **Everything is on record.** Every decision, including forecasts logged without a
   trade, goes to the journal, which scores the beliefs once markets resolve.

### Public desks: one sandbox per visitor

`cup/sandbox.py` is the shared core: a sandbox owns a paper exchange with a random seed,
its own SQLite store, journal, kill switch and a manual clock, all under one temporary
directory, and `sandbox.routes` maps the page's requests onto the bot. Nothing in it
touches the network (references are the scenario's bundled quotes), so the same code is
served two ways.

**In the browser** (`cup/browser.py`, `docs/desk/`). The live demo on the site needs no
server at all. `docs/desk/loader.js` loads Pyodide (CPython compiled to WebAssembly) from
its CDN, unpacks `markout-desk.zip` (the 27 modules the desk imports, found by importing
it in a fresh interpreter, plus `configs/`) into Pyodide's in-memory file system, and
creates one `BrowserDesk`. It then answers every `/api/` request the desk's page makes by
calling `BrowserDesk.handle` instead of the network. Each visitor's sandbox lives and dies
with their tab, nothing they do leaves the device, and GitHub Pages serves it for free. It
starts in about six seconds on a first visit (Python, numpy and pandas download once).

**On a server** (`cup/public.py`). The HTTP version serves many visitors from one process,
using only the standard library, like the local desk:

- **Session id in a header, not a cookie.** Browsers never attach a custom header on
  their own, so there is no cross-site request forgery surface, and the page keeps
  working inside another site's iframe, where third-party cookies are blocked.
- **Limits.** Least-recently-used eviction past the session cap, idle expiry swept by a
  janitor thread, token buckets per session and per client, a cap on request bodies and
  on concurrent requests, and a bounded clock step.
- **Headers.** The page runs under a Content-Security-Policy that allows its two inline
  scripts by SHA-256 hash and nothing else (no `unsafe-inline`, no `eval`), plus
  `nosniff`, `no-referrer` and `frame-ancestors` limited to Hugging Face.
- **Operations.** One JSON log line per request (with a hash of the session id, never the
  id), `/healthz`, a clean shutdown on SIGTERM, and a listen backlog raised from
  socketserver's default of 5, which reset bursts of parallel browser connections.

The image (`Dockerfile`) installs only numpy and pandas, pinned with hashes, and runs as
uid 1000; `deploy/README.md` covers where to run it.

## The site

`docs/` is a static page with no build step and no framework: SVG charts in plain
JavaScript, and the data each lab needs embedded as JSON in the page (the 1,903 stocks of lab 3
in a file of their own, `docs/js/stocks.js`). GitHub Pages serves it directly. The browser labs
recompute things the Python code also computes (a toy queue model tuned to reproduce INTC, the
correction for touch fills, Kelly sizing with ruin, the auction cost curve), so
`tests/test_site_labs.py` runs the JavaScript in Node and compares the numbers with Python's.

## Testing

| Layer | How | Where |
|---|---|---|
| Unit and property tests | pytest, Hypothesis | `tests/` |
| Known answers | worked examples from the Deflated Sharpe paper, the Glosten–Milgrom spread, Kyle's λ, Kuhn poker's value, put–call parity | `tests/test_*` |
| Published results | the README's replications table, rebuilt from saved results (`python -m markout.replications`) | `tests/test_replications.py` |
| Leakage | corrupt every future row of the auction data; no past feature may change | `tests/test_auction_features.py` |
| C++ vs Python | bit-identical fills on randomized streams, all four models | `tests/test_cpp_equivalence.py` |
| ITCH converter | random feeds written as ITCH bytes must reproduce the synthetic exchange exactly, in Python and C++; unknown references are counted | `tests/test_lob_itch.py` |
| Whole-market simulator | every order against the Python reference, on random feeds cut at random places | `tests/test_lob_market.py` |
| Orders to work, market maker | every order and every fill against Python versions built on the reference, on random feeds | `tests/test_lob_execution.py`, `tests/test_lob_maker.py` |
| C++ on broken input | random, cut and corrupted feeds under AddressSanitizer and UndefinedBehaviorSanitizer | `cpp/stress.cpp` (`make sanitize`) |
| Whole-exchange study | a made-up market with a planted fill gap; the study has to find it | `tests/test_lob_exchange.py` |
| Trading-desk study | made-up desks with planted costs and profits; the later days must have no say in any choice | `tests/test_lob_desks.py` |
| Tool server | the answers equal the library's, over the protocol, in memory and as a process; hostile rules are refused | `tests/test_server.py`, `tests/test_lob_explore.py`, `tests/test_lob_rules.py` |
| JavaScript vs Python | the browser labs against the Python implementation | `tests/test_site_labs.py` |
| Docs | the site matches its generator; every Python block in USAGE.md runs | `tests/test_docs.py`, `tests/test_usage.py` |
| Hosted desk | isolation, eviction, expiry, limits, CSP, logs | `tests/test_cup_public.py` |
| In-browser desk | the same routes and answers; the bundle runs on its own | `tests/test_cup_browser.py` |
| Browser | the site's labs, the in-browser desk on Pyodide, the hosted desk, in Chrome | `tests/e2e/` (`pytest -m e2e`) |
| Container | build, `/healthz`, a session, a clock step, clean stop | CI job `container` |

Tests that need the downloaded datasets skip themselves, so CI runs everything else. CI
(`.github/workflows/tests.yml`) installs the exact versions in `requirements.lock`, then
runs ruff (lint and format), mypy over the whole package, the tests with a coverage floor,
the C++ stress test under sanitizers, the browser tests, and the container smoke test. CodeQL scans the Python and JavaScript
on every pull request, every push to `main` and once a week.

## Repository layout

```
src/markout/        the package (research packages above, plus cli.py, server.py, site.py, readme.py)
cpp/                C++17: fill simulator, feed handler, three whole-market simulators, stress test, pybind11 bindings
tests/              pytest suite; tests/e2e/ drives a browser; tests/js/ runs the labs in Node
reports/            generated reports, figures (light and dark) and results/*.json
docs/               the site (GitHub Pages), the desk in the browser (docs/desk/), the API reference
configs/            the paper contest scenario and the decision-journal template
scripts/            data downloads and the demo video recorder
deploy/             the hosted desk's pinned requirements and Hugging Face Space card
paper/scripts/      analyses behind the fill-model paper
```
