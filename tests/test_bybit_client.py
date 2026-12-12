import pandas as pd
import pytest

from cci_divergence.market_data.bybit import BybitMarketData


def test_rejects_unsupported_interval():
    with pytest.raises(ValueError, match="interval"):
        BybitMarketData().fetch_ohlcv("ETHUSDT", "5m", 1, 2)


def test_rejects_invalid_time_range():
    with pytest.raises(ValueError, match="start_ms"):
        BybitMarketData().fetch_ohlcv("ETHUSDT", "15m", 10, 10)


def test_rejects_invalid_symbol():
    with pytest.raises(ValueError, match="symbol"):
        BybitMarketData().fetch_ohlcv("ETH/USDT", "15m", 1, 2)


def test_empty_result_has_utc_datetime_index(monkeypatch):
    client = BybitMarketData()
    monkeypatch.setattr(client, "_request_page", lambda params: [])
    frame = client.fetch_ohlcv("ETHUSDT", "15m", 1, 2)
    assert frame.empty
    assert isinstance(frame.index, pd.DatetimeIndex)
    assert str(frame.index.tz) == "UTC"


def test_page_is_sorted_deduplicated_and_window_filtered(monkeypatch):
    client = BybitMarketData()
    rows = [
        ["900000", "3", "4", "2", "3.5", "10", "35"],
        ["0", "1", "2", "0.5", "1.5", "5", "7.5"],
        ["0", "1", "2", "0.5", "1.5", "5", "7.5"],
        ["1800000", "4", "5", "3", "4.5", "11", "49.5"],
    ]
    monkeypatch.setattr(client, "_request_page", lambda params: rows)
    frame = client.fetch_ohlcv("ETHUSDT", "15m", 0, 1_000_000)
    assert frame.index.is_monotonic_increasing
    assert frame.index.is_unique
    assert list(frame["close"]) == [1.5, 3.5]
    assert str(frame.index.tz) == "UTC"


def test_api_error_is_reported(monkeypatch):
    client = BybitMarketData()
    def fail(params):
        from cci_divergence.market_data.bybit import BybitMarketDataError
        raise BybitMarketDataError("synthetic API error")
    monkeypatch.setattr(client, "_request_page", fail)
    with pytest.raises(RuntimeError, match="synthetic API error"):
        client.fetch_ohlcv("ETHUSDT", "1h", 1, 3_600_001)
