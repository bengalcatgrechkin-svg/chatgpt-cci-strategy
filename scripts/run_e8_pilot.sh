#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
data=pilot_data/binance_ethusdt_2026_11
python -m cci_divergence.backtesting.run_e8 --data-dir "$data" \
  --mark "$data/ETHUSDT-1m-2026-11.zip" \
  --funding "$data/ETHUSDT-fundingRate-2026-11.zip" "$@"
