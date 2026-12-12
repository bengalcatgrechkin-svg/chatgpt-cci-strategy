"""Predeclared volatility regimes and closed-minute impulse detector."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Regime:
    name: str
    stop_atr: float
    structural_floor_atr: float
    structural_buffer_atr: float
    reward: float
    max_bars: int
    limit_atr: float
    ttl: int


CALM = Regime("calm", 1.25, 1.00, 0.20, 2.25, 24, 0.10, 2)
NORMAL = Regime("normal", 1.50, 1.25, 0.25, 2.00, 20, 0.15, 2)
HOT = Regime("hot", 1.85, 1.50, 0.35, 1.50, 12, 0.25, 1)


def regime(ratio):
    if not np.isfinite(ratio) or ratio <= 0:
        return None
    return CALM if ratio < 0.85 else (HOT if ratio > 1.25 else NORMAL)


def minute_impulse(frame):
    """Flag shock at minute open + 1m; a blocked minute is blocked at its open."""
    p = frame.close.shift(1)
    tr = (
        np.maximum.reduce([frame.high - frame.low, (frame.high - p).abs(), (frame.low - p).abs()])
        / p
    )
    ret = (frame.close / frame.close.shift(5) - 1).abs()
    tr_old = tr.shift(1).rolling(120).median()
    # Non-overlapping with the currently tested five-minute move.
    ret_old = ret.shift(5).rolling(180).median()
    shock = (tr >= np.maximum(5 * tr_old, 0.0025)) | (ret >= np.maximum(4 * ret_old, 0.0055))
    known = shock.shift(1, fill_value=False)
    blocked = known.rolling(15, min_periods=1).max().astype(bool)
    return known, blocked


def adverse_burst(closes, atr, j, side):
    """Three-TF-bar net displacement plus at least two opposing closes."""
    if j < 3 or not np.isfinite(atr[j - 3]) or atr[j - 3] <= 0:
        return False
    sign = 1 if side == "long" else -1
    path = closes[j - 3 : j + 1]
    return (
        sign * (path[-1] - path[0]) <= -2.5 * atr[j - 3] and (sign * np.diff(path) < 0).sum() >= 2
    )
