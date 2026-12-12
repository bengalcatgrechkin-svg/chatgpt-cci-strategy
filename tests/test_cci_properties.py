import numpy as np
import pandas as pd
import pytest

from cci_divergence.indicators.cci import calculate_cci


def _ohlc(values):
    close = pd.Series(values, dtype=float)
    return close, close, close


def test_known_three_point_ramp_is_cci_plus_100():
    high, low, close = _ohlc([1, 2, 3])
    assert calculate_cci(high, low, close, period=3).iloc[2] == pytest.approx(100.0)


def test_constant_prices_produce_nan_not_infinity():
    high, low, close = _ohlc([42, 42, 42, 42])
    result = calculate_cci(high, low, close, period=3)
    assert result.iloc[2:].isna().all()
    assert not np.isinf(result.dropna()).any()


def test_translation_and_positive_scaling_invariance():
    high, low, close = _ohlc([10, 12, 9, 15, 13, 17])
    original = calculate_cci(high, low, close, period=3)
    shifted = calculate_cci(high + 1000, low + 1000, close + 1000, period=3)
    scaled = calculate_cci(high * 7, low * 7, close * 7, period=3)
    pd.testing.assert_series_equal(original, shifted)
    pd.testing.assert_series_equal(original, scaled)


def test_future_candle_does_not_change_past_cci():
    high, low, close = _ohlc([10, 12, 9, 15, 13, 17])
    original = calculate_cci(high, low, close, period=3)
    extra = pd.Series([999.0], index=[len(high)])
    extended = calculate_cci(
        pd.concat([high, extra]),
        pd.concat([low, extra]),
        pd.concat([close, extra]),
        period=3,
    )
    pd.testing.assert_series_equal(original, extended.iloc[:len(original)])


@pytest.mark.parametrize("period", [0, 1, -3])
def test_invalid_period_is_rejected(period):
    values = pd.Series([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        calculate_cci(values, values, values, period=period)
