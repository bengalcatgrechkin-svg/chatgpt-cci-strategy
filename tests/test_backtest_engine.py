import pytest

from cci_divergence.backtesting.engine import Bar, Settings, Signal, run_backtest
from cci_divergence.backtesting.exits import ExitConfig


def sim(
    bars,
    signals,
    *,
    side_exit="atr",
    execution="market",
    funding=None,
    tf=1,
    closes=None,
    constraint=True,
    **settings,
):
    c = Settings(tf, ExitConfig(side_exit, max_bars=1), execution, **settings)
    return run_backtest(
        bars, signals, closes or {}, c, funding=funding or {}, constraint=constraint
    )


def signal(minute=0, side="long", hidden=False):
    return Signal(
        str(minute),
        minute,
        side,
        100,
        2,
        98 if side == "long" else 102,
        -120 if side == "long" else 120,
        hidden,
    )


@pytest.mark.parametrize(
    ("side", "bar", "target"),
    [
        ("long", Bar(100, 107, 99, 100), 106),
        ("short", Bar(100, 101, 93, 100), 94),
    ],
)
def test_reference_manual_market_bracket(side, bar, target):
    r = sim([Bar(150, 150, 150, 150), bar], [signal(1, side)], slip_bps=0)
    t = r["trades"][0]
    assert t["entry_minute"] == t["exit_minute"] == 1
    assert t["reason"] == "target" and t["entry_price"] == 100 and t["exit_price"] == target
    expected_cost = 500 * 0.0005 + 5 * target * 0.0002
    assert t["fees"] == pytest.approx(expected_cost)
    assert r["balance"] == pytest.approx(200 + 30 - expected_cost)


def test_funding_basis_sign_and_no_charge_on_entry():
    bars = [Bar(100, 101, 99, 100), Bar(100, 101, 99, 100), Bar(100, 101, 99, 100)]
    r = sim(
        bars,
        [signal()],
        funding={0: (0.01, 100), 1: (0.001, 101), 2: (0.001, 102)},
        closes={1: (100, 10)},
        slip_bps=0,
    )
    t = r["trades"][0]
    assert t["exit_minute"] == 1 and t["reason"] == "time"
    assert t["funding"] == pytest.approx(-0.505)
    assert t["net_pnl"] == pytest.approx(-1.005)


def test_limit_exact_touch_then_intrabar_fill_has_no_same_minute_target():
    bars = [Bar(100, 100, 99.7, 100), Bar(100, 110, 99, 100), Bar(100, 101, 99, 100)]
    r = sim(bars, [signal()], execution="near_limit", slip_bps=0)
    t = r["trades"][0]
    assert t["entry_minute"] == 1 and t["entry_intrabar"]
    assert t["entry_price"] == pytest.approx(99.7) and t["reason"] == "end_of_window"


def test_limit_expiry_and_post_only_rejection():
    r = sim([Bar(100, 100, 100, 100)] * 4, [signal(), signal(1)], execution="near_limit")
    assert r["attempts"] == [("0", 0, "limit_expired"), ("1", 1, "busy")]
    r = sim([Bar(99, 100, 98, 99)], [signal()], execution="near_limit")
    assert r["attempts"] == [("0", 0, "limit_not_passive")]


def test_closed_cci_break_executes_on_next_open_after_bar():
    bars = [Bar(100, 102, 99, 100), Bar(101, 104, 95, 100), Bar(100, 105, 97, 102)]
    r = sim(
        bars,
        [signal(hidden=True)],
        side_exit="hidden_cci",
        slip_bps=0,
        closes={1: (100, -121), 2: (100, 100)},
    )
    t = r["trades"][0]
    assert t["exit_minute"] == 1 and t["exit_price"] == 101
    assert t["reason"] == "cci_invalidation"


def test_separate_ledgers_and_isolated_loss_cap():
    bars = [Bar(100, 100, 99, 100), Bar(50, 51, 49, 50)] * 8
    ss = [signal(i) for i in range(0, 16, 2)]
    r = sim(bars, ss, slip_bps=0)
    d = sim(bars, ss, slip_bps=0, constraint=False)
    assert len(r["trades"]) == 3 and r["first_margin_block"] == 6
    assert len(d["trades"]) == 8 and d["balance"] == pytest.approx(200 - 8 * 50.25)
    assert all(t["reason"] == "liquidation_proxy" for t in d["trades"])


def test_completed_trade_is_prefix_stable():
    bars = [Bar(100, 107, 99, 100), Bar(100, 104, 99, 100)]
    before = sim(bars[:1], [signal()], slip_bps=0)
    after = sim(bars, [signal()], slip_bps=0)
    assert before["trades"] == after["trades"]
