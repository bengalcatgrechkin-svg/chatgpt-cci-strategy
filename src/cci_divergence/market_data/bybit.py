"""Bybit market-data adapter placeholder.

Implement public historical candle retrieval here first. Keep this module read-only:
no order-placement methods belong in the research version.
"""


class BybitMarketData:
    """Read-only Bybit market-data client (not implemented yet)."""

    def fetch_ohlcv(self, symbol: str, interval: str, start_ms: int, end_ms: int):
        raise NotImplementedError("Bybit historical OHLCV adapter is the next implementation step")
