"""A small, safe language for picking orders: comparisons and arithmetic on named columns.

    pick("imbalance > 0.5 and spread_ticks <= 2", {"imbalance": x, "spread_ticks": y})   # -> which rows

The text may come from anywhere. It is parsed, never executed, and only the pieces below mean something: the columns,
numbers, `and`, `or`, `not`, comparisons, `+ - * /`, `abs(x)`, `min(x, y)` and `max(x, y)`. Everything else is a
ValueError that says what is wrong.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

LONGEST = 1000  # characters
ARITHMETIC: dict[type, Callable] = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide}
COMPARE: dict[type, Callable] = {
    ast.Lt: np.less,
    ast.LtE: np.less_equal,
    ast.Gt: np.greater,
    ast.GtE: np.greater_equal,
    ast.Eq: np.equal,
    ast.NotEq: np.not_equal,
}
FUNCTIONS: dict[str, tuple[int, Callable]] = {"abs": (1, np.abs), "min": (2, np.minimum), "max": (2, np.maximum)}
GRAMMAR = "a rule compares columns and numbers, with and, or, not, + - * /, abs(x), min(x, y), max(x, y)"


def pick(rule: str, columns: Mapping[str, np.ndarray]) -> np.ndarray:
    """The rows `rule` selects, as a boolean mask."""
    n = len(next(iter(columns.values())))
    if len(rule) > LONGEST:
        raise ValueError(f"the rule is longer than {LONGEST} characters")

    def truth(x: Any) -> np.ndarray:
        if np.asarray(x).dtype != bool:
            raise ValueError("and, or, not and the rule itself need comparisons, such as imbalance > 0.5")
        return np.broadcast_to(x, n)

    def go(e: ast.expr) -> Any:
        match e:
            case ast.BoolOp(op=ast.And()):
                return np.logical_and.reduce([truth(go(x)) for x in e.values])
            case ast.BoolOp():
                return np.logical_or.reduce([truth(go(x)) for x in e.values])
            case ast.UnaryOp(op=ast.Not()):
                return ~truth(go(e.operand))
            case ast.UnaryOp(op=ast.USub()):
                return np.negative(number(go(e.operand)))
            case ast.BinOp() if type(e.op) in ARITHMETIC:
                return ARITHMETIC[type(e.op)](number(go(e.left)), number(go(e.right)))
            case ast.Compare() if all(type(op) in COMPARE for op in e.ops):
                sides = [number(go(x)) for x in (e.left, *e.comparators)]
                return np.logical_and.reduce(
                    [np.broadcast_to(COMPARE[type(op)](a, b), n) for op, a, b in zip(e.ops, sides, sides[1:])]
                )
            case ast.Name():
                if e.id not in columns:
                    raise ValueError(f"no column named {e.id!r}; there are {', '.join(columns)}")
                return columns[e.id]
            case ast.Constant(value=int() | float() as x) if not isinstance(x, bool):
                return float(x)
            case ast.Call(func=ast.Name(id=name), keywords=[]) if name in FUNCTIONS:
                count, f = FUNCTIONS[name]
                if len(e.args) != count:
                    raise ValueError(f"{name} takes {count} value{'s' if count > 1 else ''}")
                return f(*(number(go(x)) for x in e.args))
        raise ValueError(GRAMMAR)

    def number(x: Any) -> Any:
        if np.asarray(x).dtype == bool:
            raise ValueError("a comparison cannot be used as a number")
        return x

    try:
        with np.errstate(all="ignore"):
            return np.array(truth(go(ast.parse(rule.strip(), mode="eval").body)))
    except SyntaxError as e:
        raise ValueError(f"cannot read the rule ({e.msg}); {GRAMMAR}") from None
    except (RecursionError, MemoryError, OverflowError):
        raise ValueError("the rule is nested too deeply, or a number in it is too large") from None
