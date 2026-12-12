"""Descriptive CCI-divergence event study; intentionally not a trade simulator."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from cci_divergence.indicators.cci import calculate_cci
from cci_divergence.market_data.bybit import BybitMarketData
from cci_divergence.signals.divergences import DIVERGENCE_TYPES, detect_divergences
from cci_divergence.signals.pivots import find_confirmed_pivots

CCI_PERIODS = (14, 20, 30, 40)
HORIZONS = (5, 10, 20, 40, 80)
OHLCV_COLUMNS = ("open", "high", "low", "close", "volume")


def validate_candles(frame: pd.DataFrame, interval_minutes: int = 15) -> dict:
    """Validate closed OHLCV candles and return a compact integrity summary."""
    missing = [column for column in OHLCV_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"missing OHLCV columns: {missing}")
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
        raise ValueError("candle index must be timezone-aware DatetimeIndex")
    if str(frame.index.tz) != "UTC":
        raise ValueError("candle index must be UTC")
    if not frame.index.is_monotonic_increasing or not frame.index.is_unique:
        raise ValueError("candle timestamps must be sorted and unique")
    values = frame.loc[:, OHLCV_COLUMNS].astype(float)
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError("OHLCV values must be finite")
    if (values["high"] < values[["open", "close", "low"]].max(axis=1)).any():
        raise ValueError("high is inconsistent with open/close/low")
    if (values["low"] > values[["open", "close", "high"]].min(axis=1)).any():
        raise ValueError("low is inconsistent with open/close/high")
    if (values["volume"] < 0).any():
        raise ValueError("volume cannot be negative")
    expected = pd.Timedelta(minutes=interval_minutes)
    gaps = int((frame.index.to_series().diff().dropna() > expected).sum())
    return {
        "rows": int(len(frame)),
        "start_utc": frame.index[0].isoformat() if len(frame) else None,
        "end_utc": frame.index[-1].isoformat() if len(frame) else None,
        "duplicate_timestamps": int(frame.index.duplicated().sum()),
        "gap_count": gaps,
        "expected_interval_minutes": interval_minutes,
    }


def _atr(frame: pd.DataFrame, period: int = 14) -> pd.Series:
    previous_close = frame["close"].shift(1)
    true_range = pd.concat(
        [
            frame["high"] - frame["low"],
            (frame["high"] - previous_close).abs(),
            (frame["low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    # Wilder ATR: seed with the arithmetic mean of the first period TR values,
    # then apply the recursive Wilder smoothing formula.
    result = pd.Series(np.nan, index=frame.index, dtype="float64")
    if len(true_range) >= period:
        result.iloc[period - 1] = float(true_range.iloc[:period].mean())
        for i in range(period, len(true_range)):
            result.iloc[i] = (
                result.iloc[i - 1] * (period - 1) + float(true_range.iloc[i])
            ) / period
    return result


def build_indicator_frame(candles: pd.DataFrame, cci_periods: Iterable[int] = CCI_PERIODS) -> pd.DataFrame:
    """Calculate and return the full indicator time series used by the study."""
    result = pd.DataFrame(index=candles.index)
    for period in cci_periods:
        result[f"cci_{int(period)}"] = calculate_cci(
            candles["high"], candles["low"], candles["close"], int(period)
        )
    result["atr14"] = _atr(candles)
    median_volume = candles["volume"].rolling(20, min_periods=10).median()
    result["relative_volume20"] = candles["volume"] / median_volume.replace(0, np.nan)
    return result


def _describe(values: Iterable[float]) -> dict:
    series = pd.Series(list(values), dtype="float64").replace([np.inf, -np.inf], np.nan).dropna()
    if series.empty:
        return {"n": 0}
    return {
        "n": int(series.size),
        "mean": float(series.mean()),
        "median": float(series.median()),
        "std": float(series.std(ddof=1)) if series.size > 1 else None,
        "p10": float(series.quantile(0.10)),
        "p25": float(series.quantile(0.25)),
        "p75": float(series.quantile(0.75)),
        "p90": float(series.quantile(0.90)),
        "min": float(series.min()),
        "max": float(series.max()),
    }


def build_event_tables(
    candles: pd.DataFrame,
    *,
    symbol: str = "ETHUSDT",
    interval: str = "15m",
    cci_periods: Iterable[int] = CCI_PERIODS,
    left_bars: int = 3,
    right_bars: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return event rows, cohort summaries and data-integrity metadata."""
    minutes = 15 if interval == "15m" else 60 if interval == "1h" else None
    if minutes is None:
        raise ValueError("supported intervals: 15m, 1h")
    integrity = validate_candles(candles, minutes)
    if len(candles) < 100:
        raise ValueError("at least 100 closed candles are required")
    frame = candles.copy()
    atr = _atr(frame)
    volume_median = frame["volume"].rolling(20, min_periods=10).median()
    relative_volume = frame["volume"] / volume_median.replace(0, np.nan)
    rows: list[dict] = []

    for period in cci_periods:
        cci = calculate_cci(frame["high"], frame["low"], frame["close"], int(period))
        pivots = find_confirmed_pivots(
            frame["high"].to_numpy(),
            frame["low"].to_numpy(),
            left_bars,
            right_bars,
        )
        events = detect_divergences(pivots, cci.to_numpy(), point_counts=(2, 3, 4))
        for event in events:
            confirmation = int(event.confirmation_index)
            if confirmation >= len(frame):
                continue
            pivot_times = [frame.index[i] for i in event.pivot_indices]
            pivot_atrs = [atr.iloc[i] for i in event.pivot_indices]
            confirm_close = float(frame["close"].iloc[confirmation])
            row = {
                "symbol": symbol,
                "interval": interval,
                "cci_period": int(period),
                "divergence_type": event.divergence_type,
                "pivot_count": int(event.pivot_count),
                "pivot_indices": ",".join(map(str, event.pivot_indices)),
                "pivot_times_utc": ",".join(t.isoformat() for t in pivot_times),
                "confirmation_index": confirmation,
                "confirmation_time_utc": frame.index[confirmation].isoformat(),
                "formation_bars": int(event.pivot_indices[-1] - event.pivot_indices[0]),
                "first_to_last_price_change_pct": (
                    (event.price_values[-1] / event.price_values[0] - 1.0) * 100.0
                    if event.price_values[0] else None
                ),
                "first_to_last_cci_change": float(event.cci_values[-1] - event.cci_values[0]),
                "confirmation_close": confirm_close,
                "atr14_at_confirmation": (
                    float(atr.iloc[confirmation]) if pd.notna(atr.iloc[confirmation]) else None
                ),
                "relative_volume_at_confirmation": (
                    float(relative_volume.iloc[confirmation])
                    if pd.notna(relative_volume.iloc[confirmation]) else None
                ),
                "mean_atr_at_pivots": (
                    float(np.nanmean(pivot_atrs)) if np.isfinite(pivot_atrs).any() else None
                ),
                "cci_min_at_pivots": float(min(event.cci_values)),
                "cci_max_at_pivots": float(max(event.cci_values)),
            }
            # These are descriptive path observations after confirmation, not
            # target/stop levels, trade returns, or simulated execution results.
            for horizon in HORIZONS:
                end = confirmation + horizon
                prefix = f"next_{horizon}_bars"
                if end >= len(frame):
                    row[f"{prefix}_complete"] = False
                    continue
                path = frame.iloc[confirmation + 1 : end + 1]
                row[f"{prefix}_complete"] = True
                row[f"{prefix}_close_change_pct"] = (
                    (float(path["close"].iloc[-1]) / confirm_close - 1.0) * 100.0
                    if confirm_close else None
                )
                row[f"{prefix}_max_high_change_pct"] = (
                    (float(path["high"].max()) / confirm_close - 1.0) * 100.0
                    if confirm_close else None
                )
                row[f"{prefix}_min_low_change_pct"] = (
                    (float(path["low"].min()) / confirm_close - 1.0) * 100.0
                    if confirm_close else None
                )
                row[f"{prefix}_realized_range_pct"] = (
                    (float(path["high"].max()) - float(path["low"].min()))
                    / confirm_close * 100.0 if confirm_close else None
                )
                # Count the first move from confirmation close to the first
                # subsequent close as well as all later close-to-close moves.
                close_path = pd.concat(
                    [pd.Series([confirm_close]), path["close"].reset_index(drop=True)],
                    ignore_index=True,
                )
                close_changes = close_path.diff().dropna()
                row[f"{prefix}_positive_close_bars"] = int((close_changes > 0).sum())
                row[f"{prefix}_negative_close_bars"] = int((close_changes < 0).sum())
                row[f"{prefix}_unchanged_close_bars"] = int((close_changes == 0).sum())
            rows.append(row)

    events_frame = pd.DataFrame(rows)
    summaries: list[dict] = []
    group_cols = ["symbol", "interval", "cci_period", "divergence_type", "pivot_count"]
    periods = tuple(int(p) for p in cci_periods)
    # Emit the complete 4 x 4 x 3 cohort grid, including combinations with
    # zero observations, so missing cohorts are visible rather than omitted.
    for period in periods:
        for divergence_type in DIVERGENCE_TYPES:
            for pivot_count in (2, 3, 4):
                if events_frame.empty:
                    group = events_frame
                else:
                    group = events_frame[
                        (events_frame["cci_period"] == period)
                        & (events_frame["divergence_type"] == divergence_type)
                        & (events_frame["pivot_count"] == pivot_count)
                    ]
                summary = {
                    "symbol": symbol,
                    "interval": interval,
                    "cci_period": period,
                    "divergence_type": divergence_type,
                    "pivot_count": pivot_count,
                    "event_count": int(len(group)),
                }
                for metric in (
                    "formation_bars",
                    "first_to_last_price_change_pct",
                    "first_to_last_cci_change",
                    "atr14_at_confirmation",
                    "relative_volume_at_confirmation",
                    "mean_atr_at_pivots",
                ):
                    summary[metric] = _describe(group[metric].dropna()) if metric in group else {"n": 0}
                for horizon in HORIZONS:
                    prefix = f"next_{horizon}_bars"
                    complete = (
                        group[group[f"{prefix}_complete"] == True]
                        if f"{prefix}_complete" in group else group.iloc[0:0]
                    )
                    summary[f"{prefix}_complete_n"] = int(len(complete))
                    for metric in (
                        "close_change_pct", "max_high_change_pct",
                        "min_low_change_pct", "realized_range_pct",
                        "positive_close_bars", "negative_close_bars",
                        "unchanged_close_bars",
                    ):
                        key = f"{prefix}_{metric}"
                        summary[key] = _describe(complete[key].dropna()) if key in complete else {"n": 0}
                summaries.append(summary)
    return events_frame, pd.DataFrame(summaries), integrity


def run_study(
    symbol: str,
    interval: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    output_dir: Path,
) -> dict:
    """Download closed candles and write reproducible CSV/JSON/Markdown outputs."""
    start = pd.Timestamp(start)
    end = pd.Timestamp(end)
    if start.tzinfo is None or end.tzinfo is None:
        raise ValueError("start and end must include timezone information")
    start_ms, end_ms = int(start.tz_convert("UTC").timestamp() * 1000), int(end.tz_convert("UTC").timestamp() * 1000)
    candles = BybitMarketData().fetch_ohlcv(symbol, interval, start_ms, end_ms)
    output_dir.mkdir(parents=True, exist_ok=True)
    candles.to_csv(output_dir / "candles.csv")
    build_indicator_frame(candles).to_csv(output_dir / "indicators.csv")
    events, cohorts, integrity = build_event_tables(candles, symbol=symbol, interval=interval)
    events.to_csv(output_dir / "events.csv", index=False)
    cohorts.to_json(output_dir / "cohort_summary.json", orient="records", indent=2)
    type_summaries: list[dict] = []
    for divergence_type in DIVERGENCE_TYPES:
        group = events[events["divergence_type"] == divergence_type] if not events.empty else events
        item = {"symbol": symbol, "interval": interval, "divergence_type": divergence_type,
                "event_count": int(len(group))}
        for horizon in HORIZONS:
            prefix = f"next_{horizon}_bars"
            complete = group[group[f"{prefix}_complete"] == True] if f"{prefix}_complete" in group else group.iloc[0:0]
            item[f"{prefix}_complete_n"] = int(len(complete))
            for metric in ("close_change_pct", "max_high_change_pct", "min_low_change_pct", "realized_range_pct"):
                key = f"{prefix}_{metric}"
                item[key] = _describe(complete[key].dropna()) if key in complete else {"n": 0}
        type_summaries.append(item)
    (output_dir / "type_summary.json").write_text(
        json.dumps(type_summaries, indent=2), encoding="utf-8"
    )
    manifest = {
        "symbol": symbol,
        "interval": interval,
        "requested_start_utc": start.tz_convert("UTC").isoformat(),
        "requested_end_utc": end.tz_convert("UTC").isoformat(),
        "cci_periods": list(CCI_PERIODS),
        "pivot_left_bars": 3,
        "pivot_right_bars": 3,
        "horizons_in_candles": list(HORIZONS),
        "integrity": integrity,
        "event_count": int(len(events)),
        "cohort_count": int(len(cohorts)),
        "type_summary_count": int(len(type_summaries)),
        "atr_method": "Wilder smoothing, seeded by the first-period mean true range",
        "interpretation": "Descriptive historical event study; not a trade simulation or profitability test.",
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    report = [
        f"# CCI divergence event study: {symbol} {interval}",
        "",
        f"- Candles: {integrity['rows']}",
        f"- UTC range: {integrity['start_utc']} — {integrity['end_utc']}",
        f"- Timestamp gaps: {integrity['gap_count']}",
        f"- Confirmed events: {len(events)}",
        f"- Cohorts: {len(cohorts)} (all CCI-period × divergence-type × pivot-count combinations)",
        "",
        "## Event counts and descriptive post-confirmation movement",
        "",
        "| Divergence type | Events | 5-bar median close change (%) | 20-bar median close change (%) | 80-bar median close change (%) |",
        "|---|---:|---:|---:|---:|",
        *[
            "| {kind} | {count} | {h5} | {h20} | {h80} |".format(
                kind=item["divergence_type"],
                count=item["event_count"],
                h5=(f"{item['next_5_bars_close_change_pct'].get('median', float('nan')):.4f}"
                    if item["next_5_bars_close_change_pct"].get("n", 0) else "n/a"),
                h20=(f"{item['next_20_bars_close_change_pct'].get('median', float('nan')):.4f}"
                     if item["next_20_bars_close_change_pct"].get("n", 0) else "n/a"),
                h80=(f"{item['next_80_bars_close_change_pct'].get('median', float('nan')):.4f}"
                     if item["next_80_bars_close_change_pct"].get("n", 0) else "n/a"),
            )
            for item in type_summaries
        ],
        "",
        "These rows are descriptive summaries, not a ranking of signals or a measure of trading success. "
        "Event counts may overlap across CCI periods and pivot counts; observations are not independent.",
        "",
        "## Files",
        "",
        "- events.csv: event-level observations, including forward close changes and positive/negative/unchanged close-bar counts.",
        "- cohort_summary.json: all 48 cohorts, including empty cohorts, with distributions by CCI period and pivot count.",
        "- type_summary.json: aggregate descriptive distributions for each of the four divergence types.",
        "- indicators.csv and candles.csv: source time series used by the study.",
        "- run_manifest.json: parameters and integrity metadata.",
        "",
        "This is a historical descriptive event study. It does not simulate orders, fees, funding, stops, targets, position management, or profitability.",
    ]
    (output_dir / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", default="ETHUSDT")
    parser.add_argument("--interval", choices=("15m", "1h"), default="15m")
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--output", type=Path, default=Path("results/event_study/ETHUSDT/15m/30d"))
    args = parser.parse_args()
    if args.days < 1:
        parser.error("--days must be positive")
    end = pd.Timestamp.now(tz="UTC").floor("15min" if args.interval == "15m" else "1h")
    start = end - pd.Timedelta(days=args.days)
    result = run_study(args.symbol, args.interval, start, end, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
