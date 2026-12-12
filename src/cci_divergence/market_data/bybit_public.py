"""Read-only public Bybit OHLCV adapter using CCXT.

Public market candles do not require API credentials. This module has no
private account or order-placement methods.
"""
from __future__ import annotations

from typing import Any

import pandas as pd


COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]


def normalize_ohlcv(rows: list[list[Any]]) -> pd.DataFrame:
    """Normalize CCXT OHLCV rows and validate order, timestamps and price bounds."""
    if not rows:
        return pd.DataFrame({
            "timestamp": pd.Series(dtype="datetime64[ns, UTC]"),
            "open": pd.Series(dtype="float64"),
            "high": pd.Series(dtype="float64"),
            "low": pd.Series(dtype="float64"),
            "close": pd.Series(dtype="float64"),
            "volume": pd.Series(dtype="float64"),
        })

    frame = pd.DataFrame(rows, columns=COLUMNS)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], unit="ms", utc=True).astype("datetime64[ns, UTC]")
    for column in COLUMNS[1:]:
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype(float)

    if frame["timestamp"].duplicated().any():
        raise ValueError("duplicate candle timestamps")
    if not frame["timestamp"].is_monotonic_increasing:
        raise ValueError("candles must be sorted oldest to newest")
    if (frame["high"] < frame[["open", "close", "low"]].max(axis=1)).any():
        raise ValueError("invalid candle high")
    if (frame["low"] > frame[["open", "close", "high"]].min(axis=1)).any():
        raise ValueError("invalid candle low")
    if (frame["volume"] < 0).any():
        raise ValueError("volume cannot be negative")
    return frame.reset_index(drop=True)


async def fetch_public_ohlcv(
    symbol: str = "ETH/USDT:USDT",
    timeframe: str = "15m",
    since_ms: int | None = None,
    limit: int = 200,
) -> pd.DataFrame:
    """Fetch a small public candle sample. Last candle may still be open.

    Caller must remove the still-forming candle before indicators/backtests.
    """
    if limit < 1 or limit > 1000:
        raise ValueError("limit must be between 1 and 1000")
    try:
        import ccxt.async_support as ccxt
    except ImportError as exc:
        raise RuntimeError("Install CCXT with: pip install ccxt") from exc

    exchange = ccxt.bybit({"enableRateLimit": True, "options": {"defaultType": "swap"}})
    try:
        await exchange.load_markets()
        rows = await exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=since_ms, limit=limit)
        return normalize_ohlcv(rows)
    finally:
        await exchange.close()
