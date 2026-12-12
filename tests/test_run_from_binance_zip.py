import hashlib
import zipfile
from datetime import date

import pandas as pd
import pytest

from cci_divergence.research.run_from_binance_zip import aggregate_timeframe, load_binance_1m


def test_aggregate_complete_minutes_to_15m():
    idx = pd.date_range("2026-11-12T09:00:00Z", periods=30, freq="min")
    frame = pd.DataFrame({
        "open": range(100, 130), "high": range(101, 131),
        "low": range(99, 129), "close": range(100, 130),
        "volume": [1.0] * 30, "turnover": [2.0] * 30,
    }, index=idx)
    result = aggregate_timeframe(frame, "15min", 15)
    assert len(result) == 2
    assert result.iloc[0]["open"] == 100
    assert result.iloc[0]["close"] == 114
    assert result.iloc[0]["volume"] == 15


def test_aggregate_rejects_incomplete_groups():
    idx = pd.date_range("2026-11-12T09:00:00Z", periods=14, freq="min")
    frame = pd.DataFrame({
        "open": [1.0] * 14, "high": [2.0] * 14, "low": [0.5] * 14,
        "close": [1.0] * 14, "volume": [1.0] * 14, "turnover": [2.0] * 14,
    }, index=idx)
    with pytest.raises(ValueError, match="incomplete"):
        aggregate_timeframe(frame, "15min", 15)
