import pytest

from cci_divergence.signals.pivots import find_confirmed_pivots


def test_pivot_waits_for_all_right_confirmation_bars():
    highs = [1, 2, 5, 3, 2, 1]
    lows = [0, 1, 2, 1, 0, 0]
    assert find_confirmed_pivots(highs, lows, 1, 2, as_of_index=3) == []
    found = find_confirmed_pivots(highs, lows, 1, 2, as_of_index=4)
    assert any(p.kind == "high" and p.pivot_index == 2 and p.confirmation_index == 4 for p in found)


def test_plateau_is_not_accepted_as_unique_pivot():
    highs = [1, 3, 5, 5, 2]
    lows = [0, 1, 2, 1, 0]
    found = find_confirmed_pivots(highs, lows, 1, 1)
    assert not any(p.kind == "high" for p in found)


def test_future_extension_does_not_change_already_confirmed_pivots():
    highs = [1, 2, 5, 3, 2, 1]
    lows = [0, 1, 2, 1, 0, 0]
    before = find_confirmed_pivots(highs, lows, 1, 2)
    after = find_confirmed_pivots(highs + [100, 101], lows + [0, 0], 1, 2)
    assert [p for p in after if p.confirmation_index < len(highs)] == before


@pytest.mark.parametrize("highs,lows,left,right", [
    ([1, 2], [0, 1], 0, 1),
    ([1, 2], [0], 1, 1),
    ([1, float("nan")], [0, 0], 1, 1),
    ([0, 2], [1, 1], 1, 1),
])
def test_invalid_pivot_inputs_are_rejected(highs, lows, left, right):
    with pytest.raises(ValueError):
        find_confirmed_pivots(highs, lows, left, right)
