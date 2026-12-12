# Market data layout

Store normalized candle datasets under data/market/<SYMBOL>/<INTERVAL>/.

First validation target: ETHUSDT linear perpetual, 15m and 1h, one recent completed 30-day window. Keep raw candles separate from derived indicators.

All timestamps are UTC. Never commit large generated candle files; keep small manifests with source, retrieval time, symbol, interval, first/last candle, row count, code revision and data checksum.
