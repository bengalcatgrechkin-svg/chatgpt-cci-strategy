# First market-data test: ETHUSDT

## Scope

- Venue: Bybit public V5 market data
- Market: linear USDT perpetual
- Symbol: ETHUSDT
- Intervals: 15m and 1h
- Window: last 30 fully completed UTC days
- Credentials: none; public endpoints only

## Validation gates

1. API return code is successful.
2. Timestamps are UTC, ascending and unique.
3. OHLC values are numeric and high is not below low.
4. No still-forming candle is present.
5. Missing intervals and duplicates are counted and reported.
6. Downloaded row count is close to the expected count (2880 for 30 days at 15m; 720 at 1h), with differences explained by exact window boundaries or exchange outages.

## First run purpose

This is a data-integrity and signal-detection smoke test, not a profitability claim. Strategy ranking begins only after the detector and event timestamps pass synthetic tests. Backtests remain historical simulations; no live orders are enabled.