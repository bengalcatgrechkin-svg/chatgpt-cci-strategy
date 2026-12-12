"""Run the descriptive event study from a user-supplied OHLCV CSV.

Expected columns: timestamp, open, high, low, close, volume. Timestamps must
identify UTC candle-open times. An optional turnover column is preserved.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from cci_divergence.research.event_study import (
    CCI_PERIODS,
    HORIZONS,
    build_event_tables,
    build_indicator_frame,
)
from cci_divergence.signals.divergences import DIVERGENCE_TYPES


def load_ohlcv_csv(path: Path) -> pd.DataFrame:
    """Load an OHLCV CSV without silently sorting, filling, or deduplicating."""
    raw = pd.read_csv(path)
    raw.columns = [str(column).strip().lower() for column in raw.columns]
    if "timestamp" not in raw.columns:
        raise ValueError("CSV must contain a 'timestamp' column in UTC")
    required = ["open", "high", "low", "close", "volume"]
    missing = [column for column in required if column not in raw.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")
    try:
        index = pd.to_datetime(raw.pop("timestamp"), utc=True, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError("CSV timestamp values must be valid UTC timestamps") from exc
    if index.isna().any():
        raise ValueError("CSV contains missing timestamps")
    frame = raw.loc[:, required + (["turnover"] if "turnover" in raw.columns else [])].copy()
    for column in frame.columns:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    frame.index = pd.DatetimeIndex(index, name="timestamp")
    if not frame.index.is_monotonic_increasing:
        raise ValueError("CSV timestamps must already be sorted oldest-first")
    if not frame.index.is_unique:
        raise ValueError("CSV contains duplicate timestamps")
    return frame


def write_csv_study(
    candles: pd.DataFrame, *, symbol: str, interval: str, output_dir: Path
) -> dict:
    """Write the same descriptive event/cohort outputs using supplied candles."""
    events, cohorts, integrity = build_event_tables(
        candles, symbol=symbol, interval=interval, cci_periods=CCI_PERIODS
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    candles.to_csv(output_dir / "candles.csv")
    build_indicator_frame(candles).to_csv(output_dir / "indicators.csv")
    events.to_csv(output_dir / "events.csv", index=False)
    cohorts.to_json(output_dir / "cohort_summary.json", orient="records", indent=2)

    type_summaries = []
    for divergence_type in DIVERGENCE_TYPES:
        group = events[events["divergence_type"] == divergence_type] if not events.empty else events
        item = {
            "symbol": symbol,
            "interval": interval,
            "divergence_type": divergence_type,
            "event_count": int(len(group)),
        }
        for horizon in HORIZONS:
            prefix = f"next_{horizon}_bars"
            complete = (
                group[group[f"{prefix}_complete"] == True]
                if f"{prefix}_complete" in group else group.iloc[0:0]
            )
            item[f"{prefix}_complete_n"] = int(len(complete))
            for metric in (
                "close_change_pct", "max_high_change_pct",
                "min_low_change_pct", "realized_range_pct",
            ):
                key = f"{prefix}_{metric}"
                values = complete[key].dropna() if key in complete else pd.Series(dtype=float)
                if values.empty:
                    item[key] = {"n": 0}
                else:
                    item[key] = {
                        "n": int(values.size),
                        "mean": float(values.mean()),
                        "median": float(values.median()),
                        "p10": float(values.quantile(0.10)),
                        "p90": float(values.quantile(0.90)),
                        "min": float(values.min()),
                        "max": float(values.max()),
                    }
        type_summaries.append(item)
    (output_dir / "type_summary.json").write_text(
        json.dumps(type_summaries, indent=2), encoding="utf-8"
    )

    manifest = {
        "input_mode": "user_supplied_csv",
        "source_file": Path(candles.attrs.get("source_file", "unknown")).name,
        "symbol": symbol,
        "interval": interval,
        "start_utc": integrity["start_utc"],
        "end_utc": integrity["end_utc"],
        "cci_periods": list(CCI_PERIODS),
        "pivot_left_bars": 3,
        "pivot_right_bars": 3,
        "horizons_in_candles": list(HORIZONS),
        "integrity": integrity,
        "event_count": int(len(events)),
        "cohort_count": int(len(cohorts)),
        "atr_method": "Wilder smoothing, seeded by the first-period mean true range",
        "interpretation": "Descriptive historical event study; not a trade simulation or profitability test.",
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    report = [
        f"# Descriptive CCI event study: {symbol} {interval}",
        "",
        f"- Candles: {integrity['rows']}",
        f"- UTC range: {integrity['start_utc']} — {integrity['end_utc']}",
        f"- Timestamp gaps: {integrity['gap_count']}",
        f"- Observed events: {len(events)}",
        f"- Cohorts: {len(cohorts)}",
        "",
        "## Event counts and descriptive post-confirmation movement",
        "",
        "| Divergence type | Events | 5-bar median close change (%) | 20-bar median close change (%) | 80-bar median close change (%) |",
        "|---|---:|---:|---:|---:|",
    ]
    for item in type_summaries:
        cells = [item["divergence_type"], str(item["event_count"])]
        for horizon in (5, 20, 80):
            stats = item[f"next_{horizon}_bars_close_change_pct"]
            cells.append(f"{stats['median']:.4f}" if stats.get("n", 0) else "n/a")
        report.append("| " + " | ".join(cells) + " |")
    report += [
        "",
        "These are descriptive historical observations, not a ranking of signals or a measure of trading success. "
        "Events can overlap across CCI periods and pivot counts.",
        "",
        "## Output files",
        "",
        "- events.csv: event-level observations.",
        "- cohort_summary.json: all parameter cohorts, including empty cohorts.",
        "- type_summary.json: aggregate descriptive distributions by divergence type.",
        "- candles.csv and indicators.csv: input candles and calculated indicators.",
        "- run_manifest.json: parameters and data-integrity metadata.",
        "",
        "No orders, entries, exits, targets, stops, fees, funding, or profitability are simulated.",
    ]
    (output_dir / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--symbol", default="ETHUSDT")
    parser.add_argument("--interval", choices=("15m", "1h"), default="15m")
    parser.add_argument("--output", type=Path, default=Path("results/event_study/csv_input"))
    args = parser.parse_args()
    candles = load_ohlcv_csv(args.input_csv)
    candles.attrs["source_file"] = str(args.input_csv)
    manifest = write_csv_study(
        candles, symbol=args.symbol, interval=args.interval, output_dir=args.output
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
