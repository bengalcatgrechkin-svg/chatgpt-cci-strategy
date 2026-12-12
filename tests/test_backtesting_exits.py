import pytest

from cci_divergence.backtesting.exits import (
    CloseState,
    ExitConfig,
    PriceExit,
    make_exit_plan,
    observe_close,
    price_exit,
)


@pytest.mark.parametrize("side, stop, target", [("long", 97, 106), ("short", 103, 94)])
def test_bracket_uses_fill_not_signal_price(side, stop, target):
    plan = make_exit_plan(ExitConfig("atr"), side=side, entry=100, atr=2)
    assert (plan.stop, plan.target, plan.risk_per_unit) == (stop, target, 3)


@pytest.mark.parametrize(
    "side, pivot, stop, target",
    [
        ("long", 98, 97.5, 105),
        ("short", 102, 102.5, 95),
        ("long", 99.75, 98, 104),
        ("short", 100.25, 102, 96),
    ],
)
def test_pivot_buffer_and_floor(side, pivot, stop, target):
    plan = make_exit_plan(ExitConfig("pivot_atr"), side=side, entry=100, atr=2, pivot_price=pivot)
    assert (plan.stop, plan.target) == (stop, target)


@pytest.mark.parametrize(
    "side, pivot", [("long", 94), ("short", 106), ("long", 101), ("short", 99)]
)
def test_pivot_rejected_not_clamped_inside_or_beyond(side, pivot):
    assert (
        make_exit_plan(ExitConfig("pivot_atr"), side=side, entry=100, atr=2, pivot_price=pivot)
        is None
    )


@pytest.mark.parametrize("side, high, low, stop", [("long", 107, 96, 97), ("short", 104, 93, 103)])
def test_unknown_intraminute_order_is_stop_first(side, high, low, stop):
    plan = make_exit_plan(ExitConfig("atr"), side=side, entry=100, atr=2)
    assert price_exit(plan, open_=100, high=high, low=low) == PriceExit("stop", stop, True)


@pytest.mark.parametrize(
    "side, opening, high, low",
    [
        ("long", 95, 107, 90),
        ("short", 105, 110, 93),
    ],
)
def test_gaps_stop_at_open(side, opening, high, low):
    plan = make_exit_plan(ExitConfig("atr"), side=side, entry=100, atr=2)
    assert price_exit(plan, open_=opening, high=high, low=low) == PriceExit("stop", opening)


@pytest.mark.parametrize(
    "side, opening, high, low, target",
    [
        ("long", 107, 108, 96, 106),
        ("short", 93, 104, 92, 94),
    ],
)
def test_through_target_at_open_beats_later_stop(side, opening, high, low, target):
    plan = make_exit_plan(ExitConfig("atr"), side=side, entry=100, atr=2)
    assert price_exit(plan, open_=opening, high=high, low=low) == PriceExit("target", target)


def test_exact_target_touch_is_not_a_resting_fill():
    plan = make_exit_plan(ExitConfig("atr"), side="long", entry=100, atr=2)
    assert price_exit(plan, open_=100, high=106, low=98) is None
    assert price_exit(plan, open_=100, high=106.01, low=98) == PriceExit("target", 106)


def test_unordered_limit_entry_minute_never_awards_take():
    plan = make_exit_plan(ExitConfig("atr"), side="long", entry=100, atr=2)
    assert price_exit(plan, open_=107, high=108, low=99, intrabar_entry=True) is None
    assert price_exit(plan, open_=107, high=108, low=96, intrabar_entry=True) == PriceExit(
        "stop",
        97,
        True,
    )


@pytest.mark.parametrize("side, level, broken", [("long", -140, -141), ("short", 140, 141)])
def test_hidden_cci_invalidation_strict_and_no_fixed_take(side, level, broken):
    plan = make_exit_plan(
        ExitConfig("hidden_cci", max_bars=2),
        side=side,
        entry=100,
        atr=2,
        hidden=True,
        last_pivot_cci=level,
    )
    assert plan.target is None and plan.stop is not None
    state, reason = observe_close(plan, CloseState(), close=100, cci=level)
    assert reason is None
    assert observe_close(plan, state, close=100, cci=broken)[1] == "cci_invalidation"


@pytest.mark.parametrize("side, sign", [("long", 1), ("short", -1)])
def test_weakening_requires_favorable_excursion_and_price(side, sign):
    plan = make_exit_plan(
        ExitConfig("hidden_cci"),
        side=side,
        entry=100,
        atr=2,
        hidden=True,
        last_pivot_cci=-130 * sign,
    )
    state, reason = observe_close(plan, CloseState(), close=100 + sign, cci=99 * sign)
    assert reason is None
    state, reason = observe_close(plan, state, close=100 + sign, cci=40 * sign)
    assert reason is None
    state, reason = observe_close(plan, state, close=100 + sign, cci=140 * sign)
    assert reason is None
    state, reason = observe_close(plan, state, close=100 - sign, cci=90 * sign)
    assert reason is None
    assert observe_close(plan, state, close=100 + sign, cci=89 * sign)[1] == "cci_weakening"


def test_dynamic_exit_is_not_evaluated_for_regular_divergences():
    assert make_exit_plan(ExitConfig("hidden_cci"), side="short", entry=100, atr=2) is None


def test_time_counts_completed_bars_and_ignores_missing_cci():
    plan = make_exit_plan(
        ExitConfig("hidden_cci", max_bars=2),
        side="long",
        entry=100,
        atr=2,
        hidden=True,
        last_pivot_cci=-140,
    )
    state, reason = observe_close(plan, CloseState(), close=100, cci=None)
    assert reason is None and state.bars == 1
    state, reason = observe_close(plan, state, close=100, cci=float("nan"))
    assert reason == "time" and state.bars == 2


def test_parameters_and_market_observations_validated():
    with pytest.raises(ValueError):
        ExitConfig("atr", stop_atr=float("nan"))
    with pytest.raises(ValueError):
        make_exit_plan(ExitConfig("atr"), side="long", entry=100, atr=0)
    with pytest.raises(ValueError):
        make_exit_plan(ExitConfig("hidden_cci"), side="long", entry=100, atr=2, hidden=True)
    plan = make_exit_plan(ExitConfig("atr"), side="long", entry=100, atr=2)
    with pytest.raises(ValueError):
        price_exit(plan, open_=100, high=99, low=98)
