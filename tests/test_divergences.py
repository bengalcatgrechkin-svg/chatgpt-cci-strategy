import pytest

from cci_divergence.signals.divergences import detect_divergences
from cci_divergence.signals.pivots import Pivot


def make_pivots(kind, prices):
    return [Pivot(kind, i * 5, i * 5 + 2, price) for i, price in enumerate(prices)]


@pytest.mark.parametrize("prices,cci,expected", [
    ([10, 9], [ -100, -50], "regular_bullish"),
    ([9, 10], [ -50, -100], "hidden_bullish"),
])
def test_bullish_low_pivot_divergences(prices, cci, expected):
    pivots = make_pivots("low", prices)
    events = detect_divergences(pivots, cci, point_counts=(2,))
    assert len(events) == 1
    assert events[0].divergence_type == expected
    assert events[0].side == "long"


@pytest.mark.parametrize("prices,cci,expected", [
    ([10, 11], [100, 50], "regular_bearish"),
    ([11, 10], [50, 100], "hidden_bearish"),
])
def test_bearish_high_pivot_divergences(prices, cci, expected):
    pivots = make_pivots("high", prices)
    events = detect_divergences(pivots, cci, point_counts=(2,))
    assert len(events) == 1
    assert events[0].divergence_type == expected
    assert events[0].side == "short"


@pytest.mark.parametrize("count", [2, 3, 4])
def test_point_count_variants_are_separate(count):
    prices = [10 - i for i in range(count)]
    cci = [float(-100 + i * 10) for i in range(count)]
    events = detect_divergences(make_pivots("low", prices), cci, point_counts=(count,))
    assert len(events) == 1
    assert events[0].pivot_count == count


def test_signal_time_is_confirmation_time_not_pivot_time():
    pivots = make_pivots("low", [10, 9])
    events = detect_divergences(pivots, [-100, -50], point_counts=(2,))
    assert events[0].confirmation_index == 7
    assert events[0].confirmation_index > events[0].pivot_indices[-1]


def test_non_monotonic_sequence_is_not_classified():
    pivots = make_pivots("low", [10, 8, 9])
    events = detect_divergences(pivots, [-100, -80, -50], point_counts=(3,))
    assert events == []


def test_insufficient_cci_history_is_rejected():
    with pytest.raises(ValueError, match="does not cover"):
        detect_divergences(make_pivots("low", [10, 9]), [-100], point_counts=(2,))
