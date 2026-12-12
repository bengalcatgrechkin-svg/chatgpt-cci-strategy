"""Confirmation-safe price pivot detection.

A candidate at index i is emitted only after right_bars candles have closed.
Both the historical pivot index and later confirmation index are retained.
"""
from dataclasses import dataclass
from math import isfinite
from typing import Literal, Sequence

PivotKind = Literal["high", "low"]


@dataclass(frozen=True)
class Pivot:
    kind: PivotKind
    pivot_index: int
    confirmation_index: int
    price: float


def find_confirmed_pivots(
    highs: Sequence[float],
    lows: Sequence[float],
    left_bars: int = 3,
    right_bars: int = 3,
    *,
    as_of_index: int | None = None,
) -> list[Pivot]:
    """Find strict local highs/lows known by as_of_index.

    Equal-price plateaus are excluded in this initial version. Inputs must
    contain closed candles only. No pivot is emitted before right-side
    confirmation candles have closed.
    """
    if left_bars < 1 or right_bars < 1:
        raise ValueError("left_bars and right_bars must be >= 1")
    if len(highs) != len(lows):
        raise ValueError("highs and lows must have equal lengths")

    high_values = [float(value) for value in highs]
    low_values = [float(value) for value in lows]
    for high, low in zip(high_values, low_values):
        if not (isfinite(high) and isfinite(low)):
            raise ValueError("highs and lows must contain only finite numbers")
        if high < low:
            raise ValueError("each candle high must be >= its low")

    n = len(high_values)
    if as_of_index is None:
        as_of_index = n - 1
    if as_of_index < -1 or as_of_index >= n:
        raise ValueError("as_of_index must be between -1 and the last index")

    last_candidate = min(n - right_bars - 1, as_of_index - right_bars)
    pivots: list[Pivot] = []
    for i in range(left_bars, last_candidate + 1):
        start, end = i - left_bars, i + right_bars
        high_window = high_values[start : end + 1]
        low_window = low_values[start : end + 1]
        if high_values[i] == max(high_window) and high_window.count(high_values[i]) == 1:
            pivots.append(Pivot("high", i, i + right_bars, high_values[i]))
        if low_values[i] == min(low_window) and low_window.count(low_values[i]) == 1:
            pivots.append(Pivot("low", i, i + right_bars, low_values[i]))
    return sorted(pivots, key=lambda p: (p.confirmation_index, p.pivot_index, p.kind))
