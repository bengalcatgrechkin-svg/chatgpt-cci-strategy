"""Read-only public Bybit V5 linear perpetual kline downloader.

No API key is required. Timestamps are UTC. This module deliberately has no
order-placement methods; it is for historical research and paper simulation.
"""
from __future__ import annotations

import json
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

BASE_URL = "https://api.bybit.com/v5/market/kline"
INTERVALS = {"15m": ("15", 900_000), "1h": ("60", 3_600_000)}


class BybitMarketDataError(RuntimeError):
    """Raised for Bybit API and transport errors."""


class BybitMarketData:
    def __init__(self, timeout: int = 20, request_pause: float = 0.12):
        self.timeout = timeout
        self.request_pause = request_pause

    def _request_page(self, params: dict) -> list[list[str]]:
        url = BASE_URL + "?" + urlencode(params)
        request = Request(url, headers={"User-Agent": "cci-divergence-research/0.1"})
        try:
            with urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            raise BybitMarketDataError(f"Bybit request failed: {exc}") from exc
        if payload.get("retCode") != 0:
            raise BybitMarketDataError(
                f"Bybit error {payload.get('retCode')}: {payload.get('retMsg')}"
            )
        return payload.get("result", {}).get("list", [])

    def fetch_ohlcv(
        self, symbol: str, interval: str, start_ms: int, end_ms: int
    ) -> pd.DataFrame:
        """Fetch candles in [start_ms, end_ms), excluding the still-open candle."""
        if interval not in INTERVALS:
            raise ValueError("interval must be '15m' or '1h'")
        if start_ms < 0 or end_ms <= start_ms:
            raise ValueError("require 0 <= start_ms < end_ms")
        if not symbol or not symbol.isalnum():
            raise ValueError("symbol must contain only letters and digits")

        exchange_interval, step_ms = INTERVALS[interval]
        now_ms = int(time.time() * 1000)
        closed_end = min(end_ms, (now_ms // step_ms) * step_ms)
        page_end = closed_end - 1
        rows: list[list[str]] = []

        # Bybit returns kline pages newest-first. Move the end boundary
        # backwards after each full page so older candles are not skipped.
        while page_end >= start_ms:
            page = self._request_page({
                "category": "linear",
                "symbol": symbol.upper(),
                "interval": exchange_interval,
                "start": start_ms,
                "end": page_end,
                "limit": 1000,
            })
            if not page:
                break
            rows.extend(page)
            oldest_on_page = min(int(row[0]) for row in page)
            next_page_end = oldest_on_page - 1
            if next_page_end >= page_end:
                raise BybitMarketDataError("pagination did not advance")
            if oldest_on_page <= start_ms or len(page) < 1000:
                break
            page_end = next_page_end
            time.sleep(self.request_pause)

        columns = ["timestamp_ms", "open", "high", "low", "close", "volume", "turnover"]
        if not rows:
            empty_index = pd.DatetimeIndex([], tz="UTC", name="timestamp")
            return pd.DataFrame(
                columns=["open", "high", "low", "close", "volume", "turnover"],
                index=empty_index,
            )

        frame = pd.DataFrame(rows, columns=columns)
        frame["timestamp_ms"] = pd.to_numeric(frame["timestamp_ms"], errors="raise")
        for column in columns[1:]:
            frame[column] = pd.to_numeric(frame[column], errors="raise")
        frame = frame.drop_duplicates("timestamp_ms").sort_values("timestamp_ms")
        frame = frame[
            (frame["timestamp_ms"] >= start_ms)
            & (frame["timestamp_ms"] < closed_end)
        ].copy()
        frame["timestamp"] = pd.to_datetime(frame.pop("timestamp_ms"), unit="ms", utc=True)
        frame = frame.set_index("timestamp")
        if not frame.index.is_monotonic_increasing or not frame.index.is_unique:
            raise BybitMarketDataError("candles are not strictly ordered")
        if (frame["high"] < frame["low"]).any():
            raise BybitMarketDataError("invalid OHLC: high is below low")
        return frame[["open", "high", "low", "close", "volume", "turnover"]]
