# Market data layout

Normalized historical candles are stored under data/market/<SYMBOL>/<INTERVAL>/.

First target: ETHUSDT linear perpetual, 15m and 1h, one recent completed 30-day window. Keep raw candles separate from derived indicators. Do not commit large datasets; preserve a small manifest with exchange, category, symbol, interval, UTC range, retrieval time, row count, code revision and checksum.

All machine timestamps are UTC. The still-forming candle must be excluded.