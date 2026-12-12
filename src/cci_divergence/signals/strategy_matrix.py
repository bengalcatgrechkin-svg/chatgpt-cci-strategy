"""Deterministic experiment matrix for the first divergence comparison.

This creates reproducible signal/entry combinations only. Exit/risk settings
will be crossed in a later stage once the event-driven execution engine exists.
"""
from dataclasses import dataclass

from .divergences import DIVERGENCE_TYPES
from .entry_catalog import ENTRY_VARIANTS


@dataclass(frozen=True)
class StrategySpec:
    strategy_id: str
    divergence_type: str
    pivot_count: int
    entry_key: str


def build_initial_matrix() -> tuple[StrategySpec, ...]:
    """Return 4 classical types x 3 pivot counts x 8 entries = 96 variants."""
    specs = []
    for divergence_type in DIVERGENCE_TYPES:
        for pivot_count in (2, 3, 4):
            for entry in ENTRY_VARIANTS:
                strategy_id = f"{divergence_type}__p{pivot_count}__{entry.key.lower()}"
                specs.append(
                    StrategySpec(
                        strategy_id=strategy_id,
                        divergence_type=divergence_type,
                        pivot_count=pivot_count,
                        entry_key=entry.key,
                    )
                )
    return tuple(specs)
