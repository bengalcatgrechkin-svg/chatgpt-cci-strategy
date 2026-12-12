from dataclasses import replace

import pytest

from cci_divergence.backtesting.engine import (
    Bar,
    OrderPolicy,
    Settings,
    Signal,
    cost_target_share,
    run_backtest,
)
from cci_divergence.backtesting.exits import ExitConfig
from cci_divergence.backtesting.run_v3 import no_fee_pnl


@pytest.mark.parametrize(("resting", "fee_budget"), [(True, 0.0018), (False, 0.0028)])
def test_budget_is_two_sides_with_adverse_market_exit(resting, fee_budget):
    assert cost_target_share(100, 99, resting=resting) == pytest.approx(fee_budget / 0.01)
    assert cost_target_share(100, 101, resting=resting) == pytest.approx(fee_budget / 0.01)
    assert cost_target_share(100, None, resting=resting) == float("inf")


def test_gate_is_placement_veto_not_changed_stop_or_target():
    s = Settings(15, ExitConfig("atr"), "near_limit")
    bars = [Bar(100, 100.01, 99.97, 100), Bar(100, 101, 99.98, 100.2)]
    order = Signal("s", 0, "long", 100, 0.1, 98, -110)
    base = OrderPolicy(s.exit, 0.15, 2)

    def run(p):
        return run_backtest(
            bars, [order], {}, s, funding={}, constraint=True, order_policies={"s": p}
        )

    assert run(base)["trades"]
    assert run(replace(base, cost_target_share_cap=0.20))["attempts"] == [
        ("s", 0, "stress_cost_above_target_budget")
    ]
    other = replace(base, cost_target_share_cap=1.0)
    assert run(base)["trades"] == run(other)["trades"]


def test_no_commission_keeps_slip_funding_and_recomputes_margin_cap():
    settings = Settings(15, ExitConfig("atr"), "market")
    assert no_fee_pnl({"gross_pnl": 7, "slippage": 2, "funding": -1}, settings) == 4
    assert no_fee_pnl({"gross_pnl": -48, "slippage": 3, "funding": -1}, settings) == -50
    assert no_fee_pnl({"gross_pnl": -48, "slippage": 1, "funding": 0}, settings) == -49
