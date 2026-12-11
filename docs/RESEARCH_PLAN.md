# Research plan

## Stage 0 — reproducible foundation
- Establish package layout, settings, logging and tests.
- Keep secrets out of version control.
- Record UTC timestamps and data provenance.

## Stage 1 — data and indicator validation
- Fetch public Bybit OHLCV history for supported linear contracts.
- Normalize timestamps to UTC and validate missing/duplicate candles.
- Compare CCI output with TradingView's everget implementation on identical candles.
- Test periods 14, 20, 30 and 40.

## Stage 2 — pivots and divergence taxonomy
- Confirm pivots only after right-side candles close.
- Preserve pivot timestamp and actual confirmation timestamp separately.
- Test 2-, 3- and 4+-pivot patterns.
- Classify regular bullish/bearish, hidden bullish/bearish and early directional patterns separately.
- Add deterministic synthetic fixtures for each class.

## Stage 3 — signal and risk experiments
- Compare entry triggers, impulse filters, stop-loss and take-profit families.
- Parameterize all rules; avoid hidden defaults.
- Include fees, funding, slippage and conservative same-candle stop/target handling.

## Stage 4 — evaluation
- Debug on a short date range before longer runs.
- Use chronological train/validation/test splits and walk-forward evaluation.
- Report gross and net results, drawdown, expectancy, profit factor, trade count and costs.
- Track results by symbol, timeframe, divergence class, pivot count and market regime.
- Do not select a configuration from in-sample PnL alone.

## Stage 5 — Telegram and paper simulation
- Add owner-only Telegram commands and alerts.
- Keep the first release read-only and paper-trading only.
- Do not add real order execution to this research scaffold.
