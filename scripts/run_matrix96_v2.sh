#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
out=${1:-results/e8_matrix_v2}
python -m cci_divergence.backtesting.run_matrix_v2 --window month --output "$out/month"
python -m cci_divergence.backtesting.summarize_matrix_v2 --month "$out/month" --output "$out/report"
python -m cci_divergence.backtesting.run_matrix_v2 --window year --output "$out/year"
python -m cci_divergence.backtesting.summarize_matrix_v2 --month "$out/month" --year "$out/year" --output "$out/report"
