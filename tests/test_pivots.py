import pandas as pd
import pytest

from cci_divergence.signals.pivots import find_confirmed_pivots


def candles(highs, lows=None):
    if lows is None:
        lows = [value - 2 for value in highs]
    index = pd.date_range("2026-01-01", periods=len(highs), freq="h", tz="UTC")
    return (pd.Series(highs, index=index, dtype=float),
            pd.Series(lows, index=index, dtype=float))


def test_finds_unique_confirmed_pivot_high_and_low():
    high, low = candles([2, 3, 8, 4, 3], [1, 0, -2, 0, 1])
    pivots = find_confirmed_pivots(high, low, left_bars=2, right_bars=2)
    assert [(p.kind, p.index, p.confirmed_at_index) for p in pivots] == [
        ("high", 2, 4), ("low", 2, 4)
    ]


def test_pivot_is_not_returned_before_right_confirmation_bars_exist():
    high, low = candles([2, 3, 8, 4])
    assert find_confirmed_pivots(high, low, left_bars=2, right_bars=2) == []


def test_pivot_confirmation_timestamp_is_not_pivot_timestamp():
    high, low = candles([2, 3, 8, 4, 3])
    pivot = find_confirmed_pivots(high, low, left_bars=2, right_bars=2)[0]
    assert pivot.timestamp == high.index[2]
    assert pivot.confirmed_at == high.index[4]
    assert pivot.confirmed_at_index == 4


def test_equal_highs_do_not_create_ambiguous_pivot():
    high, low = candles([2, 8, 4, 8, 2])
    pivots = find_confirmed_pivots(high, low, left_bars=1, right_bars=1)
    assert all(p.kind != "high" for p in pivots)


def test_equal_lows_do_not_create_ambiguous_pivot():
    high, low = candles([8, 9, 8, 9, 8], [5, 2, 4, 2, 5])
    pivots = find_confirmed_pivots(high, low, left_bars=1, right_bars=1)
    assert all(p.kind != "low" for p in pivots)


def test_rejects_misaligned_series():
    high = pd.Series([2.0, 3.0, 2.0], index=[0, 1, 2])
    low = pd.Series([1.0, 0.0, 1.0], index=[1, 2, 3])
    with pytest.raises(ValueError, match="identical indexes"):
        find_confirmed_pivots(high, low)


@pytest.mark.parametrize("left,right", [(0, 1), (1, 0), (-1, 2)])
def test_rejects_invalid_confirmation_widths(left, right):
    high, low = candles([1, 3, 1, 2, 1])
    with pytest.raises(ValueError, match=">= 1"):
        find_confirmed_pivots(high, low, left_bars=left, right_bars=right)


def test_rejects_non_finite_prices():
    high, low = candles([1, 3, float("nan"), 2, 1])
    with pytest.raises(ValueError, match="finite"):
        find_confirmed_pivots(high, low)


def test_rejects_candle_where_high_is_below_low():
    high, low = candles([1, 3, 1, 2, 1])
    low.iloc[2] = high.iloc[2] + 1
    with pytest.raises(ValueError, match="high must be >="):
        find_confirmed_pivots(high, low)


def test_confirmed_pivot_result_is_prefix_stable():
    high, low = candles([2, 3, 8, 4, 3, 7, 5])
    full = find_confirmed_pivots(high, low, left_bars=2, right_bars=2)
    for end in range(1, len(high) + 1):
        prefix = find_confirmed_pivots(
            high.iloc[:end], low.iloc[:end], left_bars=2, right_bars=2
        )
        expected = [p for p in full if p.confirmed_at_index < end]
        assert prefix == expected
