"""Causal E1–E8 rules. Return the decision's closed-bar index, never a historical fill."""

from bisect import bisect_right
from math import isfinite

WAIT_BARS = 8
CCI_EXTREME = 100.0
RETEST_ATR = 0.10


def decision_indices(d, opens, highs, lows, closes, cci, atr, opposite_pivots):
    """Strict 3+3 price pivots are supplied by the same detector as E8."""
    j = d.confirmation_index
    sign = 1 if d.side == "long" else -1
    a, b = d.pivot_indices[-2:]
    bound = max(highs[a : b + 1]) if sign == 1 else min(lows[a : b + 1])
    pivot_times, pivot_prices = opposite_pivots
    # E4: break the most recent opposite pivot already confirmed when the
    # divergence is confirmed. Freeze its price, never pick pivots later.
    at = bisect_right(pivot_times, j) - 1
    structure = pivot_prices[at] if at >= 0 else None
    found = {"E1": j, "E8": j}
    if sign * (closes[j] - opens[j]) > 0:
        found["E2"] = j
    tolerance = RETEST_ATR * atr[j]
    for i in range(j, min(len(closes), j + WAIT_BARS + 1)):
        p, q = closes[i - 1], closes[i]
        if "E3" not in found and sign * (p - bound) <= 0 < sign * (q - bound):
            found["E3"] = i
        if (
            structure is not None
            and "E4" not in found
            and sign * (p - structure) <= 0 < sign * (q - structure)
        ):
            found["E4"] = i
        x, y = sign * cci[i - 1], sign * cci[i]
        if isfinite(x) and isfinite(y):
            if "E5" not in found and x <= 0 < y:
                found["E5"] = i
            if "E6" not in found and x <= -CCI_EXTREME < y:
                found["E6"] = i
        if "E3" in found and i > found["E3"]:
            if sign * (q - bound) <= -tolerance:
                # First breakout lost: don't relabel a later breakout as a retest.
                tolerance = float("nan")
            touch = lows[i] if sign == 1 else highs[i]
            if (
                "E7" not in found
                and abs(touch - bound) <= tolerance
                and sign * (q - bound) > 0
                and sign * (q - opens[i]) > 0
            ):
                found["E7"] = i
    return found
