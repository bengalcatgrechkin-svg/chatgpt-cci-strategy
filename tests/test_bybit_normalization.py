import pytest

from cci_divergence.market_data.bybit_public import normalize_ohlcv


def test_normalize_converts_timestamp_to_utc_and_prices_to_float():
    frame = normalize_ohlcv([[1700000000000, "10", "12", "9", "11", "100"]])
    assert str(frame["timestamp"].dtype) == "datetime64[ns, UTC]"
    assert frame.loc[0, "close"] == 11.0
    assert frame.loc[0, "volume"] == 100.0


def test_empty_result_has_expected_schema():
    frame = normalize_ohlcv([])
    assert list(frame.columns) == ["timestamp", "open", "high", "low", "close", "volume"]


def test_duplicate_and_unsorted_timestamps_are_rejected():
    row1 = [1700000000000, 10, 12, 9, 11, 100]
    row2 = [1700000060000, 11, 13, 10, 12, 110]
    with pytest.raises(ValueError, match="duplicate"):
        normalize_ohlcv([row1, row1])
    with pytest.raises(ValueError, match="sorted"):
        normalize_ohlcv([row2, row1])


def test_invalid_ohlc_and_negative_volume_are_rejected():
    with pytest.raises(ValueError, match="high"):
        normalize_ohlcv([[1700000000000, 10, 9, 8, 11, 1]])
    with pytest.raises(ValueError, match="negative"):
        normalize_ohlcv([[1700000000000, 10, 12, 8, 11, -1]])
