"""Confirmation-safe local pivot detection.

A candidate at index i is emitted only after right_bars candles have closed.
confirmed_at therefore records the actual availability time of the pivot;
callers must use it, not timestamp, as the earliest signal time.

Tie policy: a pivot must be the unique extreme in its full left/right window.
Equal highs/lows do not produce a pivot.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd


PivotKind = Literal["high", "low"]


@dataclass(frozen=True, slots=True)
class Pivot:
    """A local price extreme and the time at which it became knowable."""

    index: int
    timestamp: object
    price: float
    kind: PivotKind
    confirmed_at_index: int
    confirmed_at: object


def find_confirmed_pivots(
    high: pd.Series,
    low: pd.Series,
    left_bars: int = 3,
    right_bars: int = 3,
) -> list[Pivot]:
    """Return confirmed pivot highs and lows in chronological order.

    The candidate at position i is a pivot high when its high is strictly
    greater than every other high in [i-left_bars, i+right_bars].
    Pivot lows use the analogous strict minimum rule.

    A candidate is returned only if all right-side confirmation candles are
    present. Its confirmed_at timestamp is the timestamp at position
    i + right_bars. No future data beyond that confirmation point is used.
    """
    if left_bars < 1 or right_bars < 1:
        raise ValueError("left_bars and right_bars must both be >= 1")
    if not high.index.equals(low.index):
        raise ValueError("high and low must have identical indexes")
    if not high.index.is_monotonic_increasing or not high.index.is_unique:
        raise ValueError("candle index must be strictly increasing and unique")

    highs = high.to_numpy(dtype=float)
    lows = low.to_numpy(dtype=float)
    if not np.isfinite(highs).all() or not np.isfinite(lows).all():
        raise ValueError("high and low must contain only finite values")
    if np.any(highs < lows):
        raise ValueError("each candle high must be >= its low")

    window_size = left_bars + right_bars + 1
    if len(highs) < window_size:
        return []

    pivots: list[Pivot] = []
    last_candidate = len(highs) - right_bars - 1

    for i in range(left_bars, last_candidate + 1):
        start = i - left_bars
        stop = i + right_bars + 1
        high_window = highs[start:stop]
        low_window = lows[start:stop]

        if highs[i] == np.max(high_window) and np.count_nonzero(high_window == highs[i]) == 1:
            pivots.append(Pivot(i, high.index[i], float(highs[i]), "high",
                                i + right_bars, high.index[i + right_bars]))

        if lows[i] == np.min(low_window) and np.count_nonzero(low_window == lows[i]) == 1:
            pivots.append(Pivot(i, low.index[i], float(lows[i]), "low",
                                i + right_bars, low.index[i + right_bars]))

    return sorted(pivots, key=lambda p: (p.confirmed_at_index, p.index, p.kind))
