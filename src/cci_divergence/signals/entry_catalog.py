"""Independent entry-trigger catalogue for future backtest experiments.

These are definitions/IDs, not claims that a strategy is profitable. Trend and
impulse checks are filters and will be modelled separately from entry triggers.
"""
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class EntryVariant:
    key: str
    description: str
    trigger: Literal[
        "pivot_confirmation",
        "confirmation_candle",
        "local_level_breakout",
        "market_structure_shift",
        "cci_zero_cross",
        "cci_extreme_exit",
        "level_retest",
        "next_candle_open",
    ]


ENTRY_VARIANTS = (
    EntryVariant("E1", "Enter when the final required pivot is confirmed.", "pivot_confirmation"),
    EntryVariant("E2", "Enter after the confirmation candle closes in the signal direction.", "confirmation_candle"),
    EntryVariant("E3", "Enter on a close beyond the local range boundary.", "local_level_breakout"),
    EntryVariant("E4", "Enter after a defined market-structure shift.", "market_structure_shift"),
    EntryVariant("E5", "Enter after CCI crosses its zero line in the signal direction.", "cci_zero_cross"),
    EntryVariant("E6", "Enter after CCI exits an extreme zone in the signal direction.", "cci_extreme_exit"),
    EntryVariant("E7", "Enter on a retest of the broken local level.", "level_retest"),
    EntryVariant("E8", "Baseline: enter at the next candle open after signal confirmation.", "next_candle_open"),
)

FILTER_FAMILIES = (
    "trend",
    "impulse_strength",
    "relative_volume",
    "atr_regime",
    "distance_from_ema",
    "signal_expiry",
)
