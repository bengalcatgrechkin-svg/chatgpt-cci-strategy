# Binance UM ZIP input: offline descriptive CCI study

This runner consumes the 30 daily Binance USD-M Futures 1m ZIP archives already stored under `CCI_data/data/futures/um/daily/klines/ETHUSDT/1m/2026-11-12_2026-12-12`.

It verifies each SHA-256 `.CHECKSUM`, ZIP CRC, daily CSV schema, 1,440 minute rows per day, exact one-minute timestamps, OHLC consistency, and nonnegative volume. It then filters the exact UTC window **[2026-11-12 09:00, 2026-12-12 09:00)**, requiring 43,200 continuous one-minute rows.

The verified 1m source is aggregated into complete 15m (2,880 bars) and 1h (720 bars) candles. Missing or partial groups cause a hard failure; no gaps are filled and no candles are fabricated.

Run locally:

```bash
python -m pip install -e ".[dev]"
python -m cci_divergence.research.run_from_binance_zip \
  --data-dir "CCI_data/data/futures/um/daily/klines/ETHUSDT/1m/2026-11-12_2026-12-12" \
  --symbol ETHUSDT \
  --start-utc "2026-11-12T09:00:00Z" \
  --end-utc "2026-12-12T09:00:00Z" \
  --output "results/binance_30d"
```

The runner produces separate 15m and 1h descriptive studies. Each includes event rows, all parameter cohorts, four divergence-type summaries, indicators, and a report. Results describe historical price movement after confirmed events; they are not a trade simulation or profitability ranking.
