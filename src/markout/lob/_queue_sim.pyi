"""Type stub for the pybind11 extension built from cpp/bindings.cpp."""

import numpy as np
from numpy.typing import ArrayLike

MODELS: tuple[str, str, str, str]

def simulate(
    time: ArrayLike,
    type: ArrayLike,
    order_id: ArrayLike,
    size: ArrayLike,
    price: ArrayLike,
    direction: ArrayLike,
    bid_price: ArrayLike,
    bid_size: ArrayLike,
    ask_price: ArrayLike,
    ask_size: ArrayLike,
    place_idx: ArrayLike,
    side: ArrayLike,
    order_price: ArrayLike,
    order_size: ArrayLike,
    max_wait: ArrayLike,
    own: ArrayLike,
    model: int,
    l2_power: float = 1.0,
    cancels: ArrayLike | None = None,
    if_behind: float = 0.0,
    if_ahead: float = 1.0,
) -> dict[str, np.ndarray]: ...
def match_cancels(
    time: ArrayLike,
    type: ArrayLike,
    size: ArrayLike,
    price: ArrayLike,
    direction: ArrayLike,
    bid_price: ArrayLike,
    bid_size: ArrayLike,
    ask_price: ArrayLike,
    ask_size: ArrayLike,
    tau: float,
    seed: int,
) -> np.ndarray: ...
