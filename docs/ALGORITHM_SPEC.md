# Divergence and entry research specification

## Signal families

The implementation currently detects four classical families:

| Type | Price pivots | CCI at same pivots | Direction |
|---|---|---|---|
| Regular bullish | lower lows | higher lows | long hypothesis |
| Regular bearish | higher highs | lower highs | short hypothesis |
| Hidden bullish | higher lows | lower lows | long hypothesis |
| Hidden bearish | lower highs | higher highs | short hypothesis |

Early directional divergence is a separate experimental family. It is not yet implemented because its exact mathematical definition must be agreed before it is tested. It must not be silently mixed with classical divergences.

## Pivot-count variants

The first detector supports strict monotonic sequences with 2, 3 or 4 confirmed pivots. A four-pivot sequence is the first representative of the future 4+ bucket; longer sequences will be tested explicitly before being grouped as 4+.

The first version rejects equal-price plateaus. This is a declared modelling choice, not a universal definition of a pivot.

## Entry variants

Eight entry triggers are registered separately from filters:

1. E1 — enter at final pivot confirmation.
2. E2 — enter after the confirmation candle closes in the signal direction.
3. E3 — enter on close beyond a local range boundary.
4. E4 — enter after a defined market-structure shift.
5. E5 — enter after CCI crosses zero in the signal direction.
6. E6 — enter after CCI exits an extreme zone in the signal direction.
7. E7 — enter on retest of the broken local level.
8. E8 — baseline entry at the next candle open after signal confirmation.

Trend, impulse strength, relative volume, ATR regime, EMA distance and signal expiry are filters, not entry triggers.

## Execution and anti-look-ahead rules

- A pivot is available only after all right-side confirmation candles have closed.
- The signal time is the latest required pivot confirmation time.
- Historical pivot time and signal confirmation time remain separate fields.
- A simulated entry cannot be filled before the signal is available.
- The still-forming exchange candle must be excluded from closed-candle analysis.
- Backtests must include trading costs before any performance comparison.

## Current implementation limits

- Classical divergence detector: implemented for strict 2/3/4-pivot sequences.
- Early directional divergence: specification pending; not emitted.
- Eight entry triggers: catalogue only; execution logic not implemented.
- Risk management and backtest engine: not implemented.
- No profitability claim is made from unit tests.
