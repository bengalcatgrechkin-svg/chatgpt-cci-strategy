"""Classical price/CCI divergence classification.

Only confirmed price pivots are accepted. CCI is sampled at the price-pivot
index; the event becomes actionable at the latest pivot confirmation index.
Early directional divergence remains a separate experimental signal family.
"""
from dataclasses import dataclass
from typing import Literal, Sequence

from .pivots import Pivot

DivergenceType = Literal["regular_bullish", "regular_bearish", "hidden_bullish", "hidden_bearish"]
DIVERGENCE_TYPES = (
    "regular_bullish",
    "regular_bearish",
    "hidden_bullish",
    "hidden_bearish",
)
EXPERIMENTAL_SIGNAL_TYPES = ("early_directional",)


@dataclass(frozen=True)
class Divergence:
    divergence_type: DivergenceType
    side: Literal["long", "short"]
    pivot_count: int
    pivot_indices: tuple[int, ...]
    confirmation_index: int
    price_values: tuple[float, ...]
    cci_values: tuple[float, ...]


def _strictly_decreasing(values: Sequence[float]) -> bool:
    return all(a > b for a, b in zip(values, values[1:]))


def _strictly_increasing(values: Sequence[float]) -> bool:
    return all(a < b for a, b in zip(values, values[1:]))


def _classify(kind: str, prices: Sequence[float], cci: Sequence[float]) -> DivergenceType | None:
    if kind == "low":
        if _strictly_decreasing(prices) and _strictly_increasing(cci):
            return "regular_bullish"
        if _strictly_increasing(prices) and _strictly_decreasing(cci):
            return "hidden_bullish"
    elif kind == "high":
        if _strictly_increasing(prices) and _strictly_decreasing(cci):
            return "regular_bearish"
        if _strictly_decreasing(prices) and _strictly_increasing(cci):
            return "hidden_bearish"
    return None


def detect_divergences(
    pivots: Sequence[Pivot],
    cci_values: Sequence[float],
    *,
    point_counts: Sequence[int] = (2, 3, 4),
) -> list[Divergence]:
    """Detect strict consecutive 2-, 3- and 4-point divergence sequences.

    Four points are the initial measurable representative of the future 4+
    research bucket. Longer patterns will be evaluated as a separate variant.
    """
    if any(count < 2 for count in point_counts):
        raise ValueError("point_counts must contain values >= 2")

    events: list[Divergence] = []
    ordered = sorted(pivots, key=lambda p: (p.confirmation_index, p.pivot_index))
    for kind in ("low", "high"):
        same_kind = [p for p in ordered if p.kind == kind]
        for count in sorted(set(point_counts)):
            for end in range(count, len(same_kind) + 1):
                group = same_kind[end - count : end]
                indices = tuple(p.pivot_index for p in group)
                if any(index >= len(cci_values) for index in indices):
                    raise ValueError("CCI series does not cover every pivot index")
                prices = tuple(float(p.price) for p in group)
                cci = tuple(float(cci_values[index]) for index in indices)
                if not all(value == value and abs(value) != float("inf") for value in cci):
                    continue
                divergence_type = _classify(kind, prices, cci)
                if divergence_type is None:
                    continue
                events.append(
                    Divergence(
                        divergence_type=divergence_type,
                        side="long" if divergence_type.endswith("bullish") else "short",
                        pivot_count=count,
                        pivot_indices=indices,
                        confirmation_index=max(p.confirmation_index for p in group),
                        price_values=prices,
                        cci_values=cci,
                    )
                )
    return sorted(events, key=lambda event: (event.confirmation_index, event.pivot_indices, event.pivot_count))
