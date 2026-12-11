import pandas as pd
import pytest

from cci_divergence.indicators.cci import calculate_cci


def test_cci_returns_nan_until_window_is_full():
    values = pd.Series([1, 2, 3, 4, 5], dtype=float)
    result = calculate_cci(values + 1, values - 1, values, period=3)
    assert result.iloc[:2].isna().all()
    assert result.iloc[2:].notna().all()


def test_cci_rejects_invalid_period():
    values = pd.Series([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        calculate_cci(values, values, values, period=1)


def test_cci_requires_matching_indexes():
    high = pd.Series([2.0, 3.0], index=[0, 1])
    low = pd.Series([1.0, 2.0], index=[1, 2])
    close = pd.Series([1.5, 2.5], index=[0, 1])
    with pytest.raises(ValueError):
        calculate_cci(high, low, close, period=2)
