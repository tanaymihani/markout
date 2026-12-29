"""Shared by the tests of the explorer and the tool server: a disk with a few made-up days in it."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from markout.lob import explore, lobster
from markout.lob.lobster import Day, Messages
from markout.lob.synthetic import random_stream

DAYS = {("XX", "2020-01-02"): 1, ("XX", "2020-01-03"): 2, ("XX", "2020-01-06"): 3, ("YY", "2020-01-02"): 4}


def session_day(stock: str, seed: int, events: int = 12_000) -> Day:
    """A random stream whose clock is stretched over a whole session, 9:30 to 16:00."""
    m, b = random_stream(np.random.default_rng(seed), events, levels=10)
    time = 34_200 + (m.time - m.time[0]) / (m.time[-1] - m.time[0]) * 23_400
    return Day(stock, Messages(time, m.type, m.order_id, m.size, m.price, m.direction, m.improved), b)


def store(day: Day, folder: Path) -> None:
    """The two files the ITCH converter would write, and the one that marks the day as finished."""
    folder.mkdir(parents=True, exist_ok=True)
    m, b = day.messages, day.book
    columns = ("time", "type", "order_id", "size", "price", "direction", "improved")
    pl.DataFrame({k: getattr(m, k) for k in columns}).write_parquet(folder / f"{day.ticker}_messages.parquet")
    sides = ("ask_price", "ask_size", "bid_price", "bid_size")
    book = {f"{k}_{i + 1}": getattr(b, k)[:, i] for i in range(b.levels) for k in sides}
    pl.DataFrame(book).write_parquet(folder / f"{day.ticker}_book.parquet")
    (folder / "stats.json").write_text("{}")


@pytest.fixture(scope="session")
def made_up_days(tmp_path_factory) -> tuple[Path, dict[tuple[str, str], Day]]:
    root = tmp_path_factory.mktemp("days")
    days = {key: session_day(key[0], seed) for key, seed in DAYS.items()}
    for (_, date), day in days.items():
        store(day, root / "itch" / date)
    return root, days


@pytest.fixture
def disk(made_up_days, monkeypatch) -> dict[tuple[str, str], Day]:
    """The converted folder holds three days of XX and one of YY; there is no 2012 sample."""
    root, days = made_up_days
    monkeypatch.setattr(lobster, "LOBSTER_DIR", root / "lobster")
    monkeypatch.setattr(lobster, "ITCH_DIR", root / "itch")
    explore.grid.cache_clear()
    yield days
    explore.grid.cache_clear()
