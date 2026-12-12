from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from cci_divergence.backtesting.engine import Bar, OrderPolicy, Settings, Signal, run_backtest
from cci_divergence.backtesting.exits import ExitConfig, make_exit_plan
from cci_divergence.backtesting.run_matrix_v2 import exit_for
from cci_divergence.backtesting.volatility_v2 import adverse_burst, minute_impulse, regime
from cci_divergence.signals.matched_pivots import (
    match_pivots,
    matched_divergences,
    oscillator_pivots,
)
from cci_divergence.signals.pivots import Pivot


def points(k, a, values, radius):
    return [Pivot(k, i, i + radius, v) for i, v in zip(a, values)]


@pytest.mark.parametrize(
    ("kind", "price", "osci", "expected"),
    [
        ("low", [99, 98, 97, 96], [-190, -180, -170, -160], "regular_bullish"),
        ("high", [101, 102, 103, 104], [190, 180, 170, 160], "regular_bearish"),
        ("low", [95, 96, 97, 98], [-160, -170, -180, -190], "hidden_bullish"),
        ("high", [105, 104, 103, 102], [160, 170, 180, 190], "hidden_bearish"),
    ],
)
def test_true_four_contains_three_and_two(kind, price, osci, expected):
    pp = points(kind, [10, 20, 30, 40], price, 3)
    oo = points(kind, [9, 21, 30, 42], osci, 2)
    entries = matched_divergences(match_pivots(pp, oo, as_of=44))
    finish = [x for x in entries if x.event.pivot_indices[-1] == 40]
    assert [x.event.pivot_count for x in finish] == [2, 3, 4]
    assert all(x.event.divergence_type == expected for x in finish)
    assert finish[-1].oscillator_indices == (9, 21, 30, 42)
    assert finish[-1].event.confirmation_index == 44
    assert all(
        40 not in x.event.pivot_indices for x in matched_divergences(match_pivots(pp, oo, as_of=43))
    )


def test_middle_cannot_be_skipped_and_unmatched_breaks_chain():
    p = points("low", [10, 20, 30, 40], [100, 101, 99, 102], 3)
    three = points("low", [10, 20, 30, 40], [-85, -90, -105, -125], 2)
    res = matched_divergences(match_pivots(p, three, as_of=44))
    assert all(x.event.pivot_count == 2 for x in res)
    p[2] = replace(p[2], price=101.5)
    three = three[:2] + three[3:]
    r = matched_divergences(match_pivots(p, three, as_of=44))
    assert len(r) == 1 and r[0].event.pivot_indices == (10, 20)


def test_tie_and_duplicate_oscillator_claim():
    p = points("low", [10, 14, 19], [100, 101, 102], 3)
    a = points("low", [8, 12, 19], [-100, -120, -130], 2)
    matches = match_pivots(p, a, as_of=22)
    assert [q.oscillator.pivot_index for q in matches] == [8, 12]
    a.pop(0)
    matches = match_pivots(p, a, as_of=23)
    assert [q.oscillator.pivot_index if q.oscillator else None for q in matches] == [12, None, 19]


def test_oscillator_plateau_and_prefix_invariance():
    a = np.resize(np.array([0, 1, 3, 5, 2, 1, 2, 3, 6, 6, 1, 0, -2, -1.0], float), 80)
    p = points("low", [13, 28, 43, 55, 69], [99, 98, 97, 96, 95], 3)
    assert not ({8, 9} & {x.pivot_index for x in oscillator_pivots(a)})
    complete = match_pivots(p, oscillator_pivots(a), as_of=79)
    for j in range(80):
        limited = match_pivots(p, oscillator_pivots(a[: j + 1]), as_of=j)
        assert [x for x in complete if x.known_at <= j] == limited


def test_minute_shock_only_blocks_after_its_close_and_for_exact_cooldown():
    n = 300
    c = np.full(n, 100.0)
    c[250:] = 100.3
    frame = pd.DataFrame({"close": c, "high": c + 0.01, "low": c - 0.01})
    events, blocked = minute_impulse(frame)
    assert np.flatnonzero(events).tolist() == [251]
    assert np.flatnonzero(blocked).tolist() == list(range(251, 266))
    events_pre, blocked_pre = minute_impulse(frame.iloc[:251])
    assert not events_pre.any() and not blocked_pre.any()


def test_adverse_burst_mirrors_and_atr_frozen_before_burst():
    a = np.array([3.0, 50.0, 50.0, 50.0])
    c = np.array([100.0, 103.0, 106.0, 108.0])
    assert adverse_burst(c, a, 3, "short")
    assert adverse_burst(200 - c, a, 3, "long")
    assert not adverse_burst(c, a, 3, "long")
    assert not adverse_burst(c, a, 2, "short")


def test_pending_cancelled_before_range_but_no_retroactive_cancellation():
    bars = [
        Bar(100, 100.02, 99.99, 100),
        Bar(100, 100.02, 99.88, 100),
        Bar(100, 100.02, 99.99, 100),
    ]
    sig = Signal("s", 0, "long", 100.0, 1.0, 98.0, -100.0)
    e = ExitConfig("atr")
    settings = Settings(15, e, "near_limit")
    opts = {"s": OrderPolicy(e, 0.10, 2)}

    def run(halt):
        return run_backtest(
            bars,
            [sig],
            {},
            settings,
            funding={},
            constraint=True,
            order_policies=opts,
            blocked_minutes=halt,
        )

    assert run(frozenset({1}))["attempts"][0][2] == "impulse_pending_cancelled"
    assert run(frozenset({0}))["attempts"][0][2] == "impulse_at_decision"
    assert run(frozenset({2}))["trades"][0]["entry_minute"] == 1


@pytest.mark.parametrize(
    ("ratio", "stop", "reward", "hold"),
    [(0.8, 1.25, 2.25, 24), (1.0, 1.50, 2.0, 20), (1.4, 1.85, 1.5, 12)],
)
def test_vol_regime_distance_and_rr(ratio, stop, reward, hold):
    e = exit_for("vol_atr", regime(ratio))
    r = make_exit_plan(e, side="short", entry=100, atr=1)
    assert (r.stop, r.target, e.max_bars) == (100 + stop, 100 - stop * reward, hold)
    control = make_exit_plan(
        exit_for("fixed_atr_control", regime(ratio)), side="short", entry=100, atr=1
    )
    assert control.stop == 101.5 and control.target == 97.0


def test_v2_no_chase_and_risk_cap():
    sig = Signal("s", 0, "long", 100.0, 1.5, 95.0, -100.0)
    e = ExitConfig("atr")
    b = Bar(101, 101.1, 99.9, 101)

    def run(bar):
        return run_backtest(
            [bar],
            [sig],
            {},
            Settings(15, e, "market"),
            funding={},
            constraint=True,
            order_policies={"s": OrderPolicy(e, 0.15, 2)},
        )

    assert run(b)["attempts"][0][2] == "chase_gap"
    assert run(Bar(100.0, 100.0, 100.0, 100.0))["attempts"][0][2] == "stop_above_risk_cap"
