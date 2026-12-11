"""Commodity Channel Index (CCI) calculation."""

import numpy as np
import pandas as pd


def calculate_cci(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 20,
) -> pd.Series:
    """Calculate CCI using typical price and rolling mean absolute deviation.

    The rolling window is aligned to the current candle. No future values are used.
    """
    if period < 2:
        raise ValueError("period must be >= 2")
    if not (high.index.equals(low.index) and high.index.equals(close.index)):
        raise ValueError("high, low and close must have identical indexes")

    typical_price = (high.astype(float) + low.astype(float) + close.astype(float)) / 3.0
    rolling_mean = typical_price.rolling(window=period, min_periods=period).mean()
    mean_deviation = typical_price.rolling(window=period, min_periods=period).apply(
        lambda values: float(np.mean(np.abs(values - np.mean(values)))),
        raw=True,
    )
    denominator = 0.015 * mean_deviation
    result = (typical_price - rolling_mean) / denominator
    return result.where(denominator != 0.0)
