"""The tool server, spoken to the way a client does: over the protocol, in memory and as a separate process."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest
from scipy import stats

pytest.importorskip("mcp", reason="the mcp extra is not installed")
import anyio  # noqa: E402
from mcp import Client  # noqa: E402
from mcp.client.stdio import StdioServerParameters  # noqa: E402

from markout import cli  # noqa: E402
from markout.lob import explore  # noqa: E402
from markout.lob.haircut import haircut  # noqa: E402
from markout.server import server, shown  # noqa: E402

XX = ["2020-01-02", "2020-01-03", "2020-01-06"]


def ask(*calls: tuple[str, dict], to=server, seen: list | None = None) -> list:
    """The answers to a few calls in one session; an error comes back as its text."""

    async def go() -> list:
        out = []

        async def note(done: float, total: float | None, message: str | None) -> None:
            if seen is not None:
                seen.append(message)

        async with Client(to) as c:
            for name, args in calls:
                r = await c.call_tool(name, args, progress_callback=note)
                out.append(r.content[0].text if r.is_error else r.structured_content or json.loads(r.content[0].text))
        return out

    return anyio.run(go)


def test_every_tool_explains_itself_and_only_reads():
    async def go():
        async with Client(server) as c:
            return (await c.list_tools()).tools

    tools = {t.name: t for t in anyio.run(go)}
    assert set(tools) == {
        *("markout_about", "markout_list_days", "markout_list_columns", "markout_test_rule", "markout_follow_orders"),
        *("markout_haircut", "markout_check_sharpe"),
    }
    for t in tools.values():
        assert t.description and t.title and t.annotations.read_only_hint and not t.annotations.open_world_hint
        for name, field in t.input_schema.get("properties", {}).items():
            assert field.get("description") or name in ("limit", "offset", "orders"), (t.name, name)


def test_about_and_what_there_is(disk):
    about, all_days, page = ask(
        ("markout_about", {}),
        ("markout_list_days", {}),
        ("markout_list_days", {"stock": "xx", "limit": 2, "offset": 1}),
    )
    assert about["fill_models"]["queue"]["real_trades_it_gets_right"] == explore.FILL_MODELS["queue"].right
    assert all_days == {"days": {"XX": XX, "YY": XX[:1]}, "total": 4, "next_offset": None}
    assert page == {"days": {"XX": XX[1:]}, "total": 3, "next_offset": None}


def test_a_rule_gets_the_answer_of_the_library_and_is_counted(disk):
    shown.clear()
    steps: list = []
    rules = [
        "imbalance > 0",
        "imbalance  >  0",
        "imbalance > 0.1",
        "imbalance > 0.2",
        "imbalance > 0.3",
        "imbalance > 0.4",
    ]
    got = ask(*(("markout_test_rule", {"stock": "xx", "days": XX, "rule": r}) for r in rules), seen=steps)
    want = explore.look("XX", XX, "imbalance > 0")
    assert {k: got[0][k] for k in want} == json.loads(json.dumps(want))
    counts = [g["results_shown_since_the_start"] for g in got]
    assert counts == [1, 1, 2, 3, 4, 5]  # a second space is not a second rule
    assert got[4]["note"] is None and "best of 5 worthless results is expected to lie about 1.2 sta" in got[5]["note"]
    split = {"stock": "XX", "days": XX, "rule": rules[0], "split_by": "imbalance", "groups": 4}
    (more, again) = ask(("markout_test_rule", split), ("markout_test_rule", split))
    assert more["results_shown_since_the_start"] == again["results_shown_since_the_start"] == 9  # every group is a try
    assert "reading XX on 2020-01-03" in steps


def test_mistakes_come_back_as_advice(disk):
    rule = {"stock": "XX", "days": XX[:1]}
    texts = ask(
        ("markout_test_rule", rule | {"rule": "__import__('os').system('true')"}),
        ("markout_test_rule", rule | {"rule": "imbalanse > 0"}),
        ("markout_test_rule", rule | {"split_by": "price"}),
        ("markout_test_rule", {"stock": "ZZ", "days": XX[:1]}),
        ("markout_test_rule", {"stock": "../../x", "days": XX[:1]}),
        ("markout_list_columns", {"stock": "XX", "day": "2020-01-04"}),
        ("markout_follow_orders", {"stock": "XX", "day": XX[0], "orders": [{"time": "10:00", "side": "up"}]}),
        ("markout_haircut", {"touch_markout_bps": 1.0, "half_spread_bps": 0.0}),
        ("markout_check_sharpe", {"returns": [0.01] * 30, "tried_rules": 5}),
    )
    for text, why in zip(
        texts,
        (
            *("a rule compares columns", "no column named 'imbalanse'; there are own_queue", "no column named 'price'"),
            *("no days of 'ZZ'; there are XX, YY", "pattern", "there are 2020-01-02, 2020-01-03"),
            *("orders.0", "greater than 0", "not all equal"),
        ),
    ):
        assert isinstance(text, str) and why in text and "Traceback" not in text, (why, text)


def test_single_orders_columns_and_the_small_calculators(disk):
    orders = [
        {"time": "10:00:00", "side": "buy"},
        {"time": "11:30:00.5", "side": "sell", "shares": 300, "wait_seconds": 5},
    ]
    follow, columns, cut, sharpe = ask(
        ("markout_follow_orders", {"stock": "XX", "day": XX[0], "orders": orders}),
        ("markout_list_columns", {"stock": "XX", "day": XX[0]}),
        ("markout_haircut", {"touch_markout_bps": 0.5, "half_spread_bps": 3.0}),
        ("markout_check_sharpe", {"returns": [0.01, -0.005, 0.02, 0.003] * 30, "tried_rules": 50}),
    )
    want = explore.follow("XX", XX[0], [explore.Order(36_000.0, 1), explore.Order(41_400.5, -1, None, 300, 5.0)])
    assert follow["orders"] == json.loads(json.dumps(want)) and set(follow["ended"]) == set(explore.ENDED)
    assert [c["column"] for c in columns["columns"]] == list(explore.COLUMNS)
    assert cut["queue_markout_bps"] == pytest.approx(haircut(0.5, 3.0).markout, abs=1e-4) and cut["warning"] is None
    assert 0 <= sharpe["probability_better_than_luck"] <= 1 and sharpe["periods"] == 120


def test_the_sharpe_interval_and_probability_belong_together():
    rng = np.random.default_rng(3)
    calm = rng.normal(0.0004, 0.01, 750)
    waves = np.convolve(
        rng.normal(0, 0.01, 755), np.ones(6) / 6**0.5, "valid"
    )  # each day shares news with the last five
    args = {"tried_rules": 20}
    a, b = ask(*(("markout_check_sharpe", args | {"returns": r.tolist()}) for r in (calm, waves)))
    for out in (a, b):
        low, high = out["interval_95"]
        z = (out["sharpe_a_year"] - out["sharpe_a_year_luck_would_reach"]) / ((high - low) / 3.92)
        assert stats.norm.cdf(z) == pytest.approx(out["probability_better_than_luck"], abs=2e-3)
    assert a["note"] is None and "depend on each other" in b["note"]


def test_as_a_process_of_its_own(tmp_path):
    """`markout mcp` on standard input and output, with an empty data folder."""
    env = os.environ | {"MARKOUT_HOME": str(tmp_path)}
    start = StdioServerParameters(command=sys.executable, args=["-m", "markout", "mcp"], env=env)
    about, empty = ask(
        ("markout_about", {}), ("markout_test_rule", {"stock": "INTC", "days": ["2012-06-21"]}), to=start
    )
    assert set(about["fill_models"]) == set(explore.FILL_MODELS)
    assert "make lobster" in empty and "MARKOUT_HOME" in empty and str(tmp_path) not in empty


def test_without_the_extra_the_command_says_what_to_install():
    code = (
        "import sys\nclass No:\n    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] == 'mcp': raise ModuleNotFoundError(name, name=name)\n"
        "sys.meta_path.insert(0, No())\nfrom markout import cli\ncli.main(['mcp'])"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 1 and 'pip install "markout-lob[mcp]"' in r.stderr and "Traceback" not in r.stderr
    assert cli.parser().parse_args(["mcp"]).fn is cli.cmd_mcp
