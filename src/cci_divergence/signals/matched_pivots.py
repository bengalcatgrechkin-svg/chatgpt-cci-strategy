"""Independent price/CCI extrema with immutable, time-ordered matching."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from math import isfinite

from .divergences import Divergence, _classify
from .pivots import Pivot

CCI_RADIUS = 2
MAX_SHIFT = 2


@dataclass(frozen=True)
class Match:
    price: Pivot
    oscillator: Pivot | None
    known_at: int


@dataclass(frozen=True)
class MatchedDivergence:
    event: Divergence
    oscillator_indices: tuple[int, ...]


def oscillator_pivots(values):
    """Strict CCI highs/lows, rejecting equal/sparse windows including NaNs."""
    points = []
    r = CCI_RADIUS
    for i in range(r, len(values) - r):
        w = tuple(map(float, values[i - r : i + r + 1]))
        if not all(map(isfinite, w)):
            continue
        v = w[r]
        others = w[:r] + w[r + 1 :]
        if v > max(others):
            points.append(Pivot("high", i, i + r, v))
        elif v < min(others):
            points.append(Pivot("low", i, i + r, v))
    return points


def match_pivots(prices, oscillators, *, as_of):
    """Match only after the whole ±2-bar CCI window can be confirmed.

    First compatible price pivot claims the nearest unused oscillator pivot;
    resolve ties by earlier CCI index. Unmatched price pivots are kept as gaps.
    """
    result = []
    for kind in ("low", "high"):
        osc = sorted((x for x in oscillators if x.kind == kind), key=lambda x: x.pivot_index)
        locations = [x.pivot_index for x in osc]
        last = -1
        for p in sorted((x for x in prices if x.kind == kind), key=lambda x: x.pivot_index):
            t = p.pivot_index
            known = max(p.confirmation_index, t + MAX_SHIFT + CCI_RADIUS)
            if known > as_of:
                break
            first = bisect_left(locations, max(t - MAX_SHIFT, last + 1))
            end = bisect_right(locations, t + MAX_SHIFT)
            valid = (q for q in osc[first:end] if q.confirmation_index <= known)
            q = min(valid, key=lambda q: (abs(q.pivot_index - t), q.pivot_index), default=None)
            if q is not None:
                last = q.pivot_index
            result.append(Match(p, q, known))
    return sorted(result, key=lambda m: (m.known_at, m.price.pivot_index, m.price.kind))


def matched_divergences(matches):
    chains = {"low": [], "high": []}
    out = []
    for m in matches:
        kind = m.price.kind
        chain = chains[kind]
        if m.oscillator is None:
            chain.clear()
            continue
        chain.append(m)
        if len(chain) > 4:
            del chain[0]
        for count in (2, 3, 4):
            if count > len(chain):
                break
            seq = chain[-count:]
            prices = tuple(a.price.price for a in seq)
            ccis = tuple(a.oscillator.price for a in seq)
            div = _classify(kind, prices, ccis)
            if div is not None:
                out.append(
                    MatchedDivergence(
                        Divergence(
                            div,
                            "long" if kind == "low" else "short",
                            count,
                            tuple(a.price.pivot_index for a in seq),
                            m.known_at,
                            prices,
                            ccis,
                        ),
                        tuple(a.oscillator.pivot_index for a in seq),
                    )
                )
    return out
