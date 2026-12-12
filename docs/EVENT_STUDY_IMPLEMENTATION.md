# Event-study implementation

This module implements descriptive analysis of confirmed CCI-divergence events.
It is intentionally separate from the trade/backtesting package.

## Run

```bash
python -m cci_divergence.research.event_study --symbol ETHUSDT --interval 15m --days 30
```

The command downloads closed Bybit linear candles and writes:
- `candles.csv` — source OHLCV candles;
- `indicators.csv` — full CCI(14/20/30/40), ATR(14) and relative-volume(20) time series;
- `events.csv` — one row per confirmed event, CCI period and pivot-count cohort;
- `cohort_summary.json` — descriptive distributions;
- `run_manifest.json` — input range and data-integrity metadata;
- `report.md` — short report.

CCI periods: 14, 20, 30, 40. Price pivots use three left and three right closed candles.
The detector checks 2-, 3- and 4-pivot sequences, with every adjacent transition
required to satisfy the divergence definition. The 80-candle horizon is approximately
20 hours on 15m candles.

Post-confirmation highs, lows and close changes are descriptive observations only.
They are not trade returns, entry rules, targets, stops or profitability metrics.
An incomplete horizon is explicitly marked incomplete and excluded from its cohort
summary. No values are extrapolated.

The report does not claim that any cohort is a good or bad trading strategy.
