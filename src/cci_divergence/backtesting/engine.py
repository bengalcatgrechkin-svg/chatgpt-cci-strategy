"""E8 historical execution core. No live I/O or exchange order routing."""

from dataclasses import dataclass
from math import isfinite
from typing import Literal

from .exits import CloseState, ExitConfig, Side, make_exit_plan, observe_close, price_exit


@dataclass(frozen=True)
class Bar:
    open: float
    high: float
    low: float
    close: float


@dataclass(frozen=True)
class Signal:
    key: str
    minute: int  # next available open, NOT the pivot or confirming bar's open
    side: Side
    close: float
    atr: float
    pivot: float
    pivot_cci: float
    hidden: bool = False


@dataclass(frozen=True)
class OrderPolicy:
    """Optional V2 placement parameters frozen on the decision bar."""

    exit: ExitConfig
    limit_offset_atr: float
    limit_ttl_bars: int
    guard_reason: str | None = None
    chase_atr: float = 0.35
    stop_fraction_cap: float = 0.02
    cost_target_share_cap: float | None = None


@dataclass(frozen=True)
class Settings:
    tf_minutes: int
    exit: ExitConfig
    execution: Literal["market", "near_limit"]
    start: float = 200
    margin: float = 50
    leverage: float = 10
    maker_bps: float = 2
    taker_bps: float = 5
    slip_bps: float = 2
    limit_offset_atr: float = 0.15
    limit_ttl_bars: int = 2
    maintenance_fraction: float = 0.005

    def __post_init__(self):
        vals = (
            self.start,
            self.margin,
            self.leverage,
            self.maker_bps,
            self.taker_bps,
            self.slip_bps,
            self.limit_offset_atr,
            self.maintenance_fraction,
        )
        if not all(isfinite(v) and v >= 0 for v in vals):
            raise ValueError("invalid monetary parameters")
        if (
            self.tf_minutes < 1
            or self.limit_ttl_bars < 1
            or self.start <= 0
            or self.margin <= 0
            or self.leverage < 1
            or self.slip_bps >= 10000
            or self.limit_offset_atr <= 0
            or self.maintenance_fraction >= 1 / self.leverage
        ):
            raise ValueError("invalid execution parameters")
        if self.execution not in ("market", "near_limit"):
            raise ValueError("unknown execution")


def cost_target_share(entry: float, target: float | None, *, resting: bool) -> float:
    """V3: stress maker/taker + adverse exit slip divided by planned target move."""
    movement = abs(target - entry) / entry if target is not None and entry > 0 else 0.0
    budget = 0.0018 if resting else 0.0028  # 4+8+6 vs 8+6+8+6 bps
    return budget / movement if movement > 0 else float("inf")


def run_backtest(
    bars: list[Bar],
    signals: list[Signal],
    closes: dict[int, tuple[float, float]],
    settings: Settings,
    *,
    funding: dict[int, tuple[float, float | None]],
    constraint: bool,
    mark_bars: list[Bar] | None = None,
    keep_equity: bool = True,
    order_policies: dict[str, OrderPolicy] | None = None,
    blocked_minutes: frozenset[int] = frozenset(),
) -> dict:
    """Run one config. Close-map keys are known-at indices; funding is (rate, mark|None).

    Funding at open applies to positions carried into that minute, before exits;
    newly opened positions do not pay. A minute index is not a known intrabar
    fill timestamp. Stop/target use trade bars; liquidation is an explicit proxy.
    """
    s = settings
    n = len(bars)
    if mark_bars is not None and len(mark_bars) != n:
        raise ValueError("mark bars must align with execution bars")
    notional = s.margin * s.leverage
    reserve = s.margin + notional * max(s.maker_bps, s.taker_bps) / 10000
    balance = peak = s.start
    dd = dd_abs = 0.0
    blocked_at = None
    busy_until = 0
    attempts, trades, equity = [], [], [(-1, s.start)]
    # Reserve only one position or pending order at a time per config.
    for sig in sorted(signals, key=lambda x: (x.minute, x.key)):
        if sig.minute < 0 or sig.minute >= n:
            attempts.append((sig.key, sig.minute, "outside_window"))
            continue
        policy = None if order_policies is None else order_policies[sig.key]
        if policy is not None and policy.guard_reason is not None:
            attempts.append((sig.key, sig.minute, policy.guard_reason))
            continue
        if sig.minute in blocked_minutes:
            attempts.append((sig.key, sig.minute, "impulse_at_decision"))
            continue
        if sig.minute < busy_until:
            attempts.append((sig.key, sig.minute, "busy"))
            continue
        if constraint and balance < reserve:
            if blocked_at is None:
                blocked_at = sig.minute
            attempts.append((sig.key, sig.minute, "insufficient_margin"))
            continue
        if not isfinite(sig.atr) or sig.atr <= 0:
            attempts.append((sig.key, sig.minute, "atr_unavailable"))
            continue
        sign = 1 if sig.side == "long" else -1
        resting = s.execution == "near_limit"
        i = sig.minute
        intrabar = False
        if resting:
            offset = s.limit_offset_atr if policy is None else policy.limit_offset_atr
            ref = sig.close - sign * offset * sig.atr
            if ref <= 0 or sign * (bars[i].open - ref) <= 0:
                attempts.append((sig.key, sig.minute, "limit_not_passive"))
                continue
            fill = ref
        else:
            ref = bars[i].open
            fill = ref * (1 + sign * s.slip_bps / 10000)
            if policy is not None and sign * (fill - sig.close) > policy.chase_atr * sig.atr:
                attempts.append((sig.key, sig.minute, "chase_gap"))
                continue
        if policy is not None and sign * (fill - sig.pivot) <= 0:
            attempts.append((sig.key, sig.minute, "pivot_breached_at_placement"))
            continue
        plan = make_exit_plan(
            s.exit if policy is None else policy.exit,
            side=sig.side,
            entry=fill,
            atr=sig.atr,
            pivot_price=sig.pivot,
            last_pivot_cci=sig.pivot_cci,
            hidden=sig.hidden,
        )
        if plan is None:
            attempts.append((sig.key, sig.minute, "exit_ineligible"))
            continue
        if policy is not None and plan.risk_per_unit > fill * policy.stop_fraction_cap:
            attempts.append((sig.key, sig.minute, "stop_above_risk_cap"))
            continue
        if (
            policy is not None
            and policy.cost_target_share_cap is not None
            and cost_target_share(fill, plan.target, resting=resting) > policy.cost_target_share_cap
        ):
            attempts.append((sig.key, sig.minute, "stress_cost_above_target_budget"))
            continue
        if resting:
            ttl = s.limit_ttl_bars if policy is None else policy.limit_ttl_bars
            end = min(n, i + ttl * s.tf_minutes)
            while i < end and i not in blocked_minutes:
                bar = bars[i]
                open_through = sign * (bar.open - ref) < 0
                range_through = bar.low < ref if sign == 1 else bar.high > ref
                if range_through:
                    intrabar = not open_through
                    break
                i += 1
            if i < end and i in blocked_minutes:
                # Flag comes from a prior closed minute, never this minute's range.
                busy_until = i
                attempts.append((sig.key, sig.minute, "impulse_pending_cancelled"))
                continue
            if i == end:
                busy_until = end
                attempts.append(
                    (sig.key, sig.minute, "limit_expired" if end < n else "end_unfilled")
                )
                continue
        attempts.append((sig.key, sig.minute, "filled"))
        qty = notional / fill
        fee_in = notional * (s.maker_bps if resting else s.taker_bps) / 10000
        funding_pnl = 0.0
        cstate = CloseState()
        # Open at i is known before its range. Only TF bars held from their start count.
        first_full_open = i + int(intrabar)
        ambiguous = False
        reason = "end_of_window"
        liq = fill * (1 - sign * (1 / s.leverage - s.maintenance_fraction))
        for j in range(i, n):
            b = bars[j]
            mark_bar = b if mark_bars is None else mark_bars[j]
            xref = b.close
            if j > i and j in funding:
                rate, mark = funding[j]
                funding_pnl -= sign * qty * (mark_bar.open if mark is None else mark) * rate
            if (not intrabar or j > i) and sign * (mark_bar.open - liq) <= 0:
                reason, xref = "liquidation_proxy", b.open
                break
            px = price_exit(
                plan, open_=b.open, high=b.high, low=b.low, intrabar_entry=intrabar and j == i
            )
            if j > i and j in closes and j - s.tf_minutes >= first_full_open:
                # If a resting stop or target is executable at this open, it wins
                # over a market exit decision made at the identical boundary.
                open_barrier = sign * (b.open - plan.stop) <= 0 or (
                    plan.target is not None and sign * (b.open - plan.target) > 0
                )
                if not open_barrier:
                    close, cci = closes[j]
                    cstate, decision = observe_close(plan, cstate, close=close, cci=cci)
                    if decision:
                        reason, xref = decision, b.open
                        break
            liq_hit = mark_bar.low <= liq if sign == 1 else mark_bar.high >= liq
            proven_open_stop = (not intrabar or j > i) and sign * (b.open - plan.stop) <= 0
            proven_open_target = (
                (not intrabar or j > i)
                and plan.target is not None
                and (sign * (b.open - plan.target) > 0)
            )
            if liq_hit and not (proven_open_stop or proven_open_target):
                reason, xref = "liquidation_proxy", liq
                ambiguous = bool(px)
                break
            if px:
                reason, xref, ambiguous = px.reason, px.reference_price, px.ambiguous
                break
            if j < n - 1:
                mark_pnl = max(-s.margin, qty * sign * (mark_bar.close - fill) + funding_pnl)
                marked = balance - fee_in + mark_pnl
                if keep_equity:
                    equity.append((j, marked))
                peak = max(peak, marked)
                dd, dd_abs = max(dd, (peak - marked) / peak), max(dd_abs, peak - marked)
        passive_exit = reason == "target"
        exit_px = xref if passive_exit else xref * (1 - sign * s.slip_bps / 10000)
        fee_out = qty * exit_px * (s.maker_bps if passive_exit else s.taker_bps) / 10000
        gross = qty * sign * (xref - ref)
        executed = qty * sign * (exit_px - fill)
        slip = gross - executed
        # Isolated proxy: settlement losses incl. funding and exit fee capped at
        # posted margin. Entry fee is paid separately from free balance.
        adjustment = max(0.0, -s.margin - (executed + funding_pnl - fee_out))
        net = executed - fee_in - fee_out + funding_pnl + adjustment
        balance += net
        peak = max(peak, balance)
        dd, dd_abs = max(dd, (peak - balance) / peak), max(dd_abs, peak - balance)
        busy_until = j + 1  # no re-entry in a minute with uncertain event ordering
        if keep_equity:
            equity.append((j, balance))
        trades.append(
            {
                "holding_minutes": j - i,
                "signal_key": sig.key,
                "side": sig.side,
                "signal_minute": sig.minute,
                "entry_minute": i,
                "exit_minute": j,
                "entry_ref": ref,
                "exit_ref": xref,
                "entry_price": fill,
                "exit_price": exit_px,
                "quantity": qty,
                "stop": plan.stop,
                "target": plan.target,
                "reason": reason,
                "entry_intrabar": intrabar,
                "ambiguous": ambiguous,
                "gross_pnl": gross,
                "slippage": slip,
                "fees": fee_in + fee_out,
                "funding": funding_pnl,
                "isolated_proxy_adjustment": adjustment,
                "net_pnl": net,
                "balance": balance,
            }
        )
    return {
        "trades": trades,
        "attempts": attempts,
        "equity": equity,
        "balance": balance,
        "drawdown_pct": 100 * dd,
        "drawdown_usdt": dd_abs,
        "first_margin_block": blocked_at,
    }
