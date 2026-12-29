"""Three ways to predict what a passive order is worth.

* `Table`: the average value per stock in cells of queue imbalance and queue ahead, the rule of report 02.
* `Trees`: LightGBM on the hand-made features.
* `Network`: PyTorch. Convolutions read the last 128 messages as they came; the result is joined with the same
  hand-made features the trees get.

All three have the same interface: `fit(train, valid, label)` and `predict(data)`, which returns two arrays with a
row per seed: the expected value of each order in bps, and its expected filled share. The answer of a model is the
average of its rows. `valid` only decides when to stop.

LightGBM and PyTorch each bring their own OpenMP library, and on macOS a process that loads both can hang, so
each is imported where it is used and the study runs them in separate processes.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from markout.learn.data import EVENT_COLUMNS, EVENTS, FEATURES, FLIP, SCALE, SWAP, Orders, lesson, load

CLIP = 10.0  # targets are cut at this many typical half-spreads
OWN_QUEUE, IMBALANCE = FEATURES.index("own queue"), FEATURES.index("imbalance")


@dataclass(frozen=True)
class Data:
    """Several stock-days, one after the other."""

    x: np.ndarray  # (n, features)
    events: np.ndarray  # (decisions, messages, columns), int8, seen from the bid
    decision: np.ndarray  # (n,) row of `events`
    side: np.ndarray  # (n,)
    stock: np.ndarray  # (n,) number of the stock
    value: np.ndarray  # (n, columns) bps
    filled: np.ndarray  # (n, columns)
    scale: np.ndarray  # (n,) bps

    def __len__(self) -> int:
        return len(self.side)

    @classmethod
    def join(cls, parts: list[tuple[int, Orders]]) -> Data:
        """From (stock number, orders of one stock-day) pairs."""
        start = np.cumsum([0] + [len(o) // 2 for _, o in parts])
        return cls(
            x=np.concatenate([o.x for _, o in parts]),
            events=np.concatenate([o.events for _, o in parts]),
            decision=np.concatenate([s + np.tile(np.arange(len(o) // 2), 2) for s, (_, o) in zip(start, parts)]),
            side=np.concatenate([o.side for _, o in parts]),
            stock=np.concatenate([np.full(len(o), k) for k, o in parts]),
            value=np.concatenate([o.value for _, o in parts]),
            filled=np.concatenate([o.filled for _, o in parts]),
            scale=np.concatenate([o.scale for _, o in parts]),
        )

    @classmethod
    def gather(cls, keys: list[tuple[int, str, str | None]], messages: bool = True) -> Data:
        """From the disk: (stock number, ticker, day) for each stock-day. The messages take most of the memory, so they
        go straight into their final place instead of being joined from copies."""
        d = cls.join([(k, load(ticker, day, messages=False)) for k, ticker, day in keys])
        if not messages:
            return d
        events, at = np.empty((len(d) // 2, EVENTS, len(EVENT_COLUMNS)), dtype=np.int8), 0
        for _, ticker, day in keys:
            part = load(ticker, day).events
            events[at : at + len(part)] = part
            at += len(part)
        return replace(d, events=events)

    def target(self, label: str) -> tuple[np.ndarray, np.ndarray]:
        """What the models learn: value in typical half-spreads, cut at `CLIP`, and the filled share."""
        value, filled = lesson(self.value, self.filled, label)
        return np.clip(value / self.scale, -CLIP, CLIP), filled


@dataclass
class Table:
    mean: np.ndarray = field(default_factory=lambda: np.zeros(0))  # value per cell, bps
    share: np.ndarray = field(default_factory=lambda: np.zeros(0))  # filled share per cell

    @staticmethod
    def _cell(d: Data) -> np.ndarray:
        tilt = np.clip(((d.x[:, IMBALANCE] + 1) / 2 * 5).astype(int), 0, 4)
        queue = np.searchsorted([-1.0, 0.0, 1.0], d.x[:, OWN_QUEUE], side="right")  # half, one and two times typical
        return (d.stock * 5 + tilt) * 4 + queue

    def fit(self, train: Data, valid: Data | None, label: str) -> Table:
        cell = self._cell(train)
        n = 20 * (int(train.stock.max()) + 1)
        count = np.bincount(cell, minlength=n)
        self.mean, self.share = (  # too few orders in a cell: do not post
            np.where(count >= 20, np.bincount(cell, y, n) / np.maximum(count, 1), 0.0)
            for y in lesson(train.value, train.filled, label)
        )
        return self

    def predict(self, d: Data) -> tuple[np.ndarray, np.ndarray]:
        cell = self._cell(d)
        return self.mean[cell][None], self.share[cell][None]


@dataclass
class Trees:
    seeds: int = 3
    leaves: int = 31
    smallest_leaf: int = 2000
    rate: float = 0.05
    rounds: int = 2000
    patience: int = 50
    threads: int = 4
    boosters: list[tuple[Any, Any]] = field(default_factory=list)

    def fit(self, train: Data, valid: Data, label: str) -> Trees:
        import lightgbm as lgb

        self.boosters = []
        targets = list(zip(train.target(label), valid.target(label)))
        for seed in range(self.seeds):
            pair = []
            for y, yv in targets:
                a = lgb.Dataset(train.x, y, free_raw_data=False)
                pair.append(
                    lgb.train(
                        dict(
                            objective="regression",
                            num_leaves=self.leaves,
                            min_data_in_leaf=self.smallest_leaf,
                            learning_rate=self.rate,
                            feature_fraction=0.7,
                            bagging_fraction=0.7,
                            bagging_freq=1,
                            seed=seed,
                            num_threads=self.threads,
                            verbosity=-1,
                        ),
                        a,
                        num_boost_round=self.rounds,
                        valid_sets=[lgb.Dataset(valid.x, yv, reference=a)],
                        callbacks=[lgb.early_stopping(self.patience, verbose=False)],
                    )
                )
            self.boosters.append((pair[0], pair[1]))
        return self

    def predict(self, d: Data) -> tuple[np.ndarray, np.ndarray]:
        value, filled = (np.stack([pair[k].predict(d.x) for pair in self.boosters]) for k in (0, 1))
        return value * d.scale, filled


def make_net(width: int, depth: int, dropout: float, patch: int) -> Any:
    """The network. Groups of `patch` messages become one step each, dilated convolutions relate the steps, and the
    newest step and the average of all steps join the hand-made features."""
    import torch
    from torch import nn

    class Block(nn.Module):
        def __init__(self, dilation: int):
            super().__init__()
            self.norm = nn.GroupNorm(1, width)
            self.mix = nn.Conv1d(width, width, 3, dilation=dilation, padding=dilation)
            self.out = nn.Conv1d(width, width, 1)
            self.drop = nn.Dropout(dropout)

        def forward(self, h: torch.Tensor) -> torch.Tensor:
            return h + self.drop(self.out(nn.functional.gelu(self.mix(self.norm(h)))))

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lift = nn.Conv1d(len(EVENT_COLUMNS), width, patch, stride=patch)
            self.blocks = nn.Sequential(*(Block(2**k) for k in range(depth)))
            self.by_hand = nn.Sequential(nn.Linear(len(FEATURES), 64), nn.GELU())
            self.head = nn.Sequential(
                nn.LayerNorm(2 * width + 64),
                nn.Linear(2 * width + 64, 64),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(64, 2),
            )

        def forward(self, x: torch.Tensor, events: torch.Tensor | None) -> torch.Tensor:
            if events is None:
                return self.head(torch.cat([x.new_zeros(len(x), 2 * width), self.by_hand(x)], 1))
            h = self.blocks(self.lift(events.transpose(1, 2)))
            return self.head(torch.cat([h[:, :, -1], h.mean(2), self.by_hand(x)], 1))

    return Net()


@dataclass
class Network:
    seeds: int = 3
    width: int = 32
    depth: int = 4
    patch: int = 4
    dropout: float = 0.2
    rate: float = 1e-3
    decay: float = 1e-2
    batch: int = 1024
    epochs: int = 3
    checks: int = 2  # times per epoch that the validation day is scored
    messages: bool = True  # False blanks the messages, which leaves a plain network on the hand-made features
    device: str = "auto"
    nets: list[Any] = field(default_factory=list)
    history: list[list[float]] = field(default_factory=list)

    def _device(self) -> str:
        import torch

        return ("mps" if torch.backends.mps.is_available() else "cpu") if self.device == "auto" else self.device

    def _batch(self, d: Data, rows: np.ndarray) -> tuple[Any, Any]:
        """The inputs of some orders, with the messages turned to the side of the order. The messages of a fold take
        half a gigabyte, so they stay where they are and only the batch goes to the GPU."""
        import torch

        dev = self._device()
        x = torch.from_numpy(((d.x[rows] - self.mean) / self.std).astype(np.float32)).to(dev)
        if not self.messages:
            return x, None
        e = torch.from_numpy(d.events[d.decision[rows]]).to(dev).float() / SCALE
        sell = torch.from_numpy(d.side[rows] < 0).to(dev)
        flip, swap = torch.from_numpy(FLIP).to(dev), torch.from_numpy(SWAP).to(dev)
        return x, torch.where(sell[:, None, None], e[..., swap] * flip, e)

    def fit(self, train: Data, valid: Data, label: str) -> Network:
        import torch

        dev = self._device()
        self.mean, self.std = train.x.mean(0), train.x.std(0) + 1e-6
        y = np.column_stack(train.target(label))
        self.centre, self.spread = y.mean(0), y.std(0) + 1e-6
        goal = ((y - self.centre) / self.spread).astype(np.float32)
        check = valid.target(label)[0]
        steps = len(train) // self.batch
        self.nets, self.history = [], []
        for seed in range(self.seeds):
            torch.manual_seed(seed)
            shuffle = np.random.default_rng(seed)
            net = make_net(self.width, self.depth, self.dropout, self.patch).to(dev)
            opt = torch.optim.AdamW(net.parameters(), lr=self.rate, weight_decay=self.decay)
            plan = torch.optim.lr_scheduler.OneCycleLR(opt, self.rate, total_steps=steps * self.epochs)
            best, kept, scores = np.inf, None, []
            for _ in range(self.epochs):
                order = shuffle.permutation(len(train))
                for k in range(steps):
                    net.train()
                    rows = order[k * self.batch : (k + 1) * self.batch]
                    loss = ((net(*self._batch(train, rows)) - torch.from_numpy(goal[rows]).to(dev)) ** 2).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                    plan.step()
                    if (k + 1) % (steps // self.checks) == 0:
                        scores.append(float(np.mean((self._run(net, valid)[:, 0] - check) ** 2)))
                        if scores[-1] < best:
                            best = scores[-1]
                            kept = {n: v.detach().clone() for n, v in net.state_dict().items()}
            if kept is not None:
                net.load_state_dict(kept)
            self.nets.append(net.eval())
            self.history.append(scores)
        return self

    def _run(self, net: Any, d: Data, size: int = 2048) -> np.ndarray:
        import torch

        net.eval()
        with torch.no_grad():
            parts = [
                net(*self._batch(d, np.arange(k, min(k + size, len(d))))).cpu().numpy() for k in range(0, len(d), size)
            ]
        return np.concatenate(parts) * self.spread + self.centre

    def predict(self, d: Data) -> tuple[np.ndarray, np.ndarray]:
        out = np.stack([self._run(net, d) for net in self.nets])
        return out[..., 0] * d.scale, out[..., 1]
