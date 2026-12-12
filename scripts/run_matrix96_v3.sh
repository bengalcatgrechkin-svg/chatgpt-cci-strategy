#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
test -d pilot_data/matrix_year || python scripts/fetch_matrix_data.py
test -d pilot_data/binance_ethusdt_2026_11 || python scripts/fetch_e8_pilot_data.py
python scripts/fetch_v3_data.py
for w in month year; do
  if ! test -s "results/e8_matrix_v2/$w/metrics.csv"; then
    python -m cci_divergence.backtesting.run_matrix_v2 --window "$w" --output "results/e8_matrix_v2/$w"
  fi
done
for w in month year; do python -m cci_divergence.backtesting.run_v3 --window "$w" --grid; done
for w in earlier december; do python -m cci_divergence.backtesting.run_v3 --window "$w"; done
python scripts/summarize_v3.py
