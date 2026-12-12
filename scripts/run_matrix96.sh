#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
month=pilot_data/binance_ethusdt_2026_11
year=pilot_data/matrix_year
out=${1:-results/e8_matrix96}
python -m cci_divergence.backtesting.run_matrix --window month --month-data "$month" --year-data "$year" --output "$out/month"
python -m cci_divergence.backtesting.summarize_matrix --month "$out/month" --output "$out/report"
python -m cci_divergence.backtesting.run_matrix --window year --month-data "$month" --year-data "$year" --output "$out/year"
for window in month year; do
  python -m cci_divergence.backtesting.run_matrix --window "$window" --month-data "$month" --year-data "$year" --frozen "$out/report/frozen_month_representatives.csv" --filters-only --output "$out/filters/$window"
done
python -m cci_divergence.backtesting.summarize_matrix --month "$out/month" --year "$out/year" --filters-dir "$out/filters" --output "$out/report"
