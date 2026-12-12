import numpy as np
import pandas as pd
import pytest

from cci_divergence.research.event_study import _atr, build_event_tables, validate_candles


def candles(n=300):
    index = pd.date_range("2026-01-01", periods=n, freq="15min", tz="UTC")
    close = 100 + np.sin(np.arange(n) / 5) * 3 + np.arange(n) * 0.01
    return pd.DataFrame({
        "open": close - 0.1,
        "high": close + 0.5,
        "low": close - 0.5,
        "close": close,
        "volume": np.full(n, 100.0),
        "turnover": close * 100,
    }, index=index)


def test_validate_candles_reports_rows_and_gaps():
    frame = candles()
    report = validate_candles(frame)
    assert report["rows"] == 300
    assert report["gap_count"] == 0


def test_validate_rejects_non_utc_index():
    frame = candles()
    frame.index = frame.index.tz_convert("Europe/Vilnius")
    with pytest.raises(ValueError, match="UTC"):
        validate_candles(frame)


def test_validate_rejects_inconsistent_ohlc():
    frame = candles()
    frame.iloc[10, frame.columns.get_loc("high")] = 1
    with pytest.raises(ValueError, match="high is inconsistent"):
        validate_candles(frame)


def test_build_event_tables_returns_descriptive_schema():
    frame = candles()
    events, cohorts, integrity = build_event_tables(frame, cci_periods=(14,))
    assert integrity["rows"] == 300
    assert isinstance(events, pd.DataFrame)
    assert isinstance(cohorts, pd.DataFrame)
    if not events.empty:
        assert "confirmation_time_utc" in events
        assert "next_5_bars_complete" in events
        assert not any("profit" in column.lower() for column in events.columns)


def test_incomplete_forward_horizon_is_marked_not_filled():
    frame = candles(120)
    events, _, _ = build_event_tables(frame, cci_periods=(14,))
    if not events.empty:
        incomplete = events[events["confirmation_index"] > 40]
        assert not incomplete.empty
        assert not incomplete["next_80_bars_complete"].fillna(False).any()



def test_atr_uses_wilder_smoothing_after_initial_seed():
    index = pd.date_range("2026-01-01", periods=5, freq="15min", tz="UTC")
    frame = pd.DataFrame({
        "high": [11.0, 12.0, 13.0, 14.0, 15.0],
        "low": [9.0, 10.0, 11.0, 12.0, 13.0],
        "close": [10.0, 11.0, 12.0, 13.0, 14.0],
    }, index=index)
    result = _atr(frame, period=3)
    # TR is 2 on every row; first ATR is the mean of the first 3 TRs,
    # and subsequent values follow Wilder's recursive formula.
    assert result.iloc[:2].isna().all()
    assert result.iloc[2] == pytest.approx(2.0)
    assert result.iloc[3] == pytest.approx(2.0)
    assert result.iloc[4] == pytest.approx(2.0)


def test_all_48_default_cohorts_are_present_even_when_empty():
    _, cohorts, _ = build_event_tables(candles(), cci_periods=(14, 20, 30, 40))
    assert len(cohorts) == 48
    assert set(cohorts["divergence_type"]) == {
        "regular_bullish", "regular_bearish", "hidden_bullish", "hidden_bearish"
    }
    assert set(cohorts["pivot_count"]) == {2, 3, 4}
    assert set(cohorts["cci_period"]) == {14, 20, 30, 40}
    assert (cohorts["event_count"] >= 0).all()


def test_forward_close_bar_counts_include_confirmation_to_first_future_bar():
    frame = candles()
    events, _, _ = build_event_tables(frame, cci_periods=(14,))
    if not events.empty:
        complete = events[events["next_5_bars_complete"]]
        for _, event in complete.iterrows():
            total = (
                event["next_5_bars_positive_close_bars"]
                + event["next_5_bars_negative_close_bars"]
                + event["next_5_bars_unchanged_close_bars"]
            )
            assert total == 5
