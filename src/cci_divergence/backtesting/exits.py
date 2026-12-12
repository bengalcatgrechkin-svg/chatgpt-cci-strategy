"""Causal exit rules for historical and paper simulations; no order routing.

Supply ATR from the last fully closed signal-timeframe bar at order placement,
then build the price bracket around the actual fill. Use 1m bars for price
barriers and only fully closed signal-timeframe bars for CCI decisions.
"""

from dataclasses import dataclass, replace
from math import isfinite
from typing import Literal

Side = Literal["long", "short"]
Family = Literal["atr", "pivot_atr", "hidden_cci"]
PriceReason = Literal["stop", "target"]
CloseReason = Literal["cci_invalidation", "cci_weakening", "time"]


def _positive(value: float) -> bool:
    return isfinite(value) and value > 0


@dataclass(frozen=True)
class ExitConfig:
    family: Family
    max_bars: int = 20
    stop_atr: float = 1.5
    reward_r: float = 2.0
    pivot_buffer_atr: float = 0.25
    pivot_min_atr: float = 1.0
    pivot_max_atr: float = 2.5
    cci_activation: float = 100.0
    cci_retrace: float = 50.0

    def __post_init__(self):
        if self.family not in ("atr", "pivot_atr", "hidden_cci"):
            raise ValueError("unknown exit family")
        if type(self.max_bars) is not int or self.max_bars < 1:
            raise ValueError("max_bars must be a positive integer")
        if not all(
            _positive(x)
            for x in (
                self.stop_atr,
                self.reward_r,
                self.pivot_min_atr,
                self.pivot_max_atr,
                self.cci_activation,
                self.cci_retrace,
            )
        ):
            raise ValueError("exit thresholds must be finite and positive")
        if not isfinite(self.pivot_buffer_atr) or self.pivot_buffer_atr < 0:
            raise ValueError("pivot_buffer_atr must be finite and nonnegative")
        if self.pivot_min_atr > self.pivot_max_atr:
            raise ValueError("invalid pivot ATR bounds")


@dataclass(frozen=True)
class ExitPlan:
    side: Side
    entry: float
    stop: float
    target: float | None
    risk_per_unit: float
    config: ExitConfig
    last_pivot_cci: float | None

    @property
    def sign(self) -> int:
        return 1 if self.side == "long" else -1


@dataclass(frozen=True)
class CloseState:
    bars: int = 0
    best_signed_cci: float | None = None


@dataclass(frozen=True)
class PriceExit:
    reason: PriceReason
    reference_price: float
    ambiguous: bool = False


def make_exit_plan(
    config: ExitConfig,
    *,
    side: Side,
    entry: float,
    atr: float,
    pivot_price: float | None = None,
    last_pivot_cci: float | None = None,
    hidden: bool = False,
) -> ExitPlan | None:
    """Return levels, or None when the setup fails a declared eligibility rule.

    For a pivot stop plan, the final confirmed price pivot must still be on
    the protective side of entry. The runner should check eligibility at the
    executable price before accepting a simulated entry (see experiment spec).
    """
    if side not in ("long", "short"):
        raise ValueError("unknown side")
    if not _positive(entry) or not _positive(atr):
        raise ValueError("entry and ATR must be finite and positive")
    sign = 1 if side == "long" else -1
    risk = atr * config.stop_atr
    if config.family == "pivot_atr":
        if pivot_price is None or not _positive(pivot_price):
            raise ValueError("finite positive final price pivot required")
        distance = sign * (entry - pivot_price)
        if distance <= 0:
            return None
        risk = max(distance + config.pivot_buffer_atr * atr, config.pivot_min_atr * atr)
        if risk > config.pivot_max_atr * atr:
            return None
    if config.family == "hidden_cci":
        if not hidden:
            return None
        if last_pivot_cci is None or not isfinite(last_pivot_cci):
            raise ValueError("finite final pivot CCI required")
    else:
        last_pivot_cci = None
    stop = entry - sign * risk
    target = None if config.family == "hidden_cci" else entry + sign * config.reward_r * risk
    if not _positive(stop) or (target is not None and not _positive(target)):
        return None
    if sign * (entry - stop) <= 0 or (target is not None and sign * (target - entry) <= 0):
        return None
    return ExitPlan(side, entry, stop, target, risk, config, last_pivot_cci)


def price_exit(
    plan: ExitPlan,
    *,
    open_: float,
    high: float,
    low: float,
    intrabar_entry: bool = False,
) -> PriceExit | None:
    """Resolve barriers on a 1m OHLC range; reference excludes slippage/fees.

    Resting target requires trade through, not an exact touch. At the open
    only a through-level target is guaranteed by this model; no improvement.
    If two barriers trade in a minute and neither is resolved at its open,
    use stop-first and report ambiguity. For a resting entry filled intrabar,
    never credit that minute's target; charge the stop if the range hit it.
    """
    if not all(map(_positive, (open_, high, low))) or not low <= open_ <= high:
        raise ValueError("invalid 1m price range")
    long = plan.side == "long"
    stop = plan.stop
    target = plan.target
    if not intrabar_entry:
        if open_ <= stop if long else open_ >= stop:
            return PriceExit("stop", open_)
        if target is not None and (open_ > target if long else open_ < target):
            return PriceExit("target", target)
    hit_stop = low <= stop if long else high >= stop
    hit_target = target is not None and (high > target if long else low < target)
    if hit_stop:
        return PriceExit("stop", stop, ambiguous=hit_target or intrabar_entry)
    if hit_target and not intrabar_entry and target is not None:
        return PriceExit("target", target)
    return None


def observe_close(
    plan: ExitPlan,
    state: CloseState,
    *,
    close: float,
    cci: float | None,
) -> tuple[CloseState, CloseReason | None]:
    """Consume one full post-entry TF bar. A close decision fills at next open.

    Caller owns time/order sequencing, disables observation after a pending
    exit, and must not replay a close. Never pass a partially held TF candle.
    """
    if not _positive(close):
        raise ValueError("close must be finite and positive")
    state = replace(state, bars=state.bars + 1)
    if plan.config.family == "hidden_cci" and cci is not None and isfinite(cci):
        signed = plan.sign * cci
        assert plan.last_pivot_cci is not None
        if signed < plan.sign * plan.last_pivot_cci:
            return state, "cci_invalidation"
        best = signed if state.best_signed_cci is None else max(state.best_signed_cci, signed)
        state = replace(state, best_signed_cci=best)
        if (
            best >= plan.config.cci_activation
            and best - signed >= plan.config.cci_retrace
            and plan.sign * (close - plan.entry) > 0
        ):
            return state, "cci_weakening"
    return state, "time" if state.bars >= plan.config.max_bars else None
