from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from cci_divergence.backtesting.entry_rules import decision_indices
from cci_divergence.backtesting.run_matrix import read_bars


def run(sign=1, length=9, opposite=((3, 10), (9, 100))):
    o = np.array([3, 4, 3, 4, 5, 8, 10, 8, 9], dtype=float)
    h = np.array([4, 8, 6, 7, 8, 10, 12, 10, 11], dtype=float)
    low = np.array([2, 3, 2, 3, 4, 7, 8.05, 8.02, 8.3], dtype=float)
    c = np.array([3, 4, 3, 4, 6, 9, 11, 9, 10], dtype=float)
    osc = np.array([-130, -125, -142, -131, -101, -1, 1, 2, 3], dtype=float)
    d = SimpleNamespace(
        confirmation_index=4, pivot_indices=(1, 3), side="long" if sign == 1 else "short"
    )
    series = (o, h, low, c) if sign == 1 else (100 - o, 100 - low, 100 - h, 100 - c)
    if sign == -1:
        opposite = (opposite[0], tuple(100 - x for x in opposite[1]))
    return decision_indices(
        d, *(x[:length] for x in series), osc[:length] * sign, np.ones(length), opposite
    )


@pytest.mark.parametrize("sign", [1, -1])
def test_all_eight_entries_and_long_short_mirror(sign):
    assert run(sign) == {"E1": 4, "E2": 4, "E3": 5, "E4": 6, "E5": 6, "E6": 5, "E7": 6, "E8": 4}


def test_entry_decisions_stable_on_prefix_and_ignore_future_opposite_pivot():
    assert run(length=6) == {k: v for k, v in run().items() if v < 6}
    assert run(opposite=((3,), (9,))) == run()


def test_no_structure_entry_without_confirmed_pivot():
    assert "E4" not in run(opposite=((), ()))


def test_mark_reader_does_not_fill_missing_minute():
    ix = pd.date_range("2026-01-01", periods=2, freq="min", tz="UTC")
    f = pd.DataFrame(
        {
            "open_time": [int(ix[0].timestamp() * 1000)],
            "open": [1],
            "high": [1],
            "low": [1],
            "close": [1],
        }
    )
    with pytest.raises(ValueError, match="missing minute"):
        read_bars(f, ix, "missing")
