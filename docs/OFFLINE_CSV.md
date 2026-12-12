# Offline descriptive event study from CSV

Use this path when the hosted runner cannot reach the public market-data endpoint.
It does not fetch data from an exchange and does not place or simulate orders.

## CSV format

The file must be UTF-8 CSV with these columns:

```csv
timestamp,open,high,low,close,volume
2026-11-01T00:00:00Z,2000.0,2005.0,1998.0,2002.0,123.45
2026-11-01T00:15:00Z,2002.0,2007.0,2001.0,2006.0,98.76
```

- `timestamp` is the candle-open time in UTC (ISO 8601 recommended).
- Candles must be sorted oldest-first and timestamps must be unique.
- Include only fully closed candles.
- OHLCV values must be numeric; no blank values or synthetic gap-filling.
- `turnover` is optional.

The loader deliberately rejects unsorted or duplicate timestamps instead of silently
changing the source data. The event-study validator also checks OHLC consistency,
finite values, nonnegative volume, and timestamp gaps.

## Run locally

Install the project and its dependencies:

```bash
python -m pip install -e .
```

Run the descriptive study:

```bash
python -m cci_divergence.research.run_from_csv \
  --input-csv ./candles.csv \
  --symbol ETHUSDT \
  --interval 15m \
  --output ./results/ETHUSDT/15m/csv
```

For hourly candles, use `--interval 1h`. The interval must match the CSV candle spacing.

## Outputs

The output directory contains:

- `candles.csv` and `indicators.csv`
- `events.csv`
- `cohort_summary.json` (all parameter cohorts, including empty ones)
- `type_summary.json`
- `run_manifest.json`
- `report.md`

The report contains descriptive historical observations only. It is not a trade
simulator and does not calculate trading success, profitability, entries, exits,
targets, stops, fees, funding, or position sizing.
