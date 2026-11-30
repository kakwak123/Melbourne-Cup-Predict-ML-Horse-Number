"""Declarative bet shapes, materialised against any field size.

A shape is an idea ("back market ranks 8-17 to win, equal stakes"), not a fixed list of bets, so
the same idea can be re-materialised against a 22-runner Cup and a 24-runner one. Everything
stakes exactly $100 so returns are directly comparable.

Beyond the contiguous equal-stake rank bands src/strategies.py already tests, this adds:
  each-way  half win / half place on the same runners - never tested here before, and the only
            leg that collected in 2026
  dutch     stake proportional to 1/(win price). On a win shape every runner in the band then
            returns the same amount, rather than every runner costing the same. Place and
            each-way legs are weighted by the same WIN prices, so their returns are NOT
            equalised (place prices are much flatter than win prices).
            Corrected 2026-12-01: this said every dutch band returns the same amount, which
            only holds for win shapes.
"""

from typing import Iterable, List, NamedTuple, Tuple

import numpy as np
import pandas as pd

Bet = Tuple[str, Tuple[int, ...], float]
STAKE = 100.0


class Shape(NamedTuple):
    kind: str          # win | place | ew | tri
    lo: int            # inclusive 1-based market rank
    hi: int            # inclusive
    staking: str = "equal"    # equal | dutch

    @property
    def width(self) -> int:
        return self.hi - self.lo + 1

    def label(self) -> str:
        stake_note = "" if self.staking == "equal" else f", {self.staking}"
        if self.kind == "tri":
            return f"box trifecta ranks {self.lo}-{self.hi} ({self.width} horses)"
        name = {"win": "win", "place": "place", "ew": "each-way"}[self.kind]
        return f"{name} ranks {self.lo}-{self.hi} ({self.width} horses{stake_note})"


def _stakes(shape: Shape, prices: np.ndarray) -> np.ndarray:
    """Per-runner stakes summing to $100. `prices` are win prices (bsp) for every bet kind, so
    dutch equalises the return of win bets only."""
    if shape.staking == "dutch":
        w = 1.0 / prices
        return STAKE * w / w.sum()
    return np.full(len(prices), STAKE / len(prices))


def materialise(shape: Shape, year_frame: pd.DataFrame) -> List[Bet]:
    """Turn a shape into bets for one Cup, or [] if the band does not fit the field."""
    n = len(year_frame)
    if shape.lo < 1 or shape.hi > n or shape.lo > shape.hi:
        return []
    ranks = list(range(shape.lo - 1, shape.hi))          # settle() indexes ranks 0-based

    if shape.kind == "tri":
        return [("tri", tuple(ranks), STAKE)]

    ordered = year_frame.sort_values("bsp", kind="stable")["bsp"].to_numpy()
    stakes = _stakes(shape, ordered[ranks])

    if shape.kind == "ew":
        # Each-way is two bets of half the stake on the same runner.
        return ([("win", (r,), s / 2) for r, s in zip(ranks, stakes)]
                + [("place", (r,), s / 2) for r, s in zip(ranks, stakes)])
    return [(shape.kind, (r,), s) for r, s in zip(ranks, stakes)]


def all_shapes(max_runners: int = 24) -> List[Shape]:
    """The full search space: every contiguous rank band, every bet kind, both staking plans."""
    out: List[Shape] = []
    for lo in range(1, max_runners + 1):
        for hi in range(lo, max_runners + 1):
            width = hi - lo + 1
            for staking in ("equal", "dutch"):
                out.append(Shape("win", lo, hi, staking))
                out.append(Shape("place", lo, hi, staking))
                out.append(Shape("ew", lo, hi, staking))
            if 3 <= width <= 8:
                out.append(Shape("tri", lo, hi))
    return out
