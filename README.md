# CCI Divergence Research Bot

Research-first Python project for detecting CCI/price divergences on Bybit market data.

> **Safety and scope:** this repository starts as a historical research and paper-trading scaffold. It does not place real orders and contains no exchange credentials.

## Initial status

- [x] Project layout and configuration scaffold
- [x] Pure CCI calculation module with unit tests
- [ ] Bybit historical-data adapter
- [ ] Confirmed-pivot detection (no look-ahead)
- [ ] Regular/hidden divergence detection (2, 3, 4+ pivots)
- [ ] Event-driven backtester with fees, funding and slippage
- [ ] Walk-forward and out-of-sample evaluation
- [ ] Telegram notifications (owner allowlist)
- [ ] Paper-trading simulation

## Quick start

Python 3.11+ is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -e ".[dev]"
pytest
```

Copy `.env.example` to `.env` only when configuring local integrations. Never commit `.env` or API keys.

## Design principles

1. A pivot is usable only after its right-side confirmation candles have closed.
2. Signal timestamps use confirmation time, not the historical pivot candle time.
3. No future candle data may influence a signal or simulated fill.
4. Every experiment records parameters, code version, data range and costs.
5. Gross and net performance are reported separately.
6. Backtests and paper trading are research tools, not evidence of future returns.

See [docs/RESEARCH_PLAN.md](docs/RESEARCH_PLAN.md) for the staged implementation plan.
