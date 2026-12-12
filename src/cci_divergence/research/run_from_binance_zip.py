"""Verify Binance UM daily ZIPs, build UTC OHLCV bars, and run descriptive CCI studies."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import zipfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from cci_divergence.research.run_from_csv import write_csv_study

BINANCE_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_asset_volume", "number_of_trades",
    "taker_buy_base_asset_volume", "taker_buy_quote_asset_volume", "ignore",
]


def _daily_paths(data_dir: Path, symbol: str, day: date) -> tuple[Path, Path]:
    stem = f"{symbol}-1m-{day.isoformat()}.zip"
    return data_dir / stem, data_dir / f"{stem}.CHECKSUM"


def _read_kline_csv(csv_bytes: bytes, archive_name: str) -> pd.DataFrame:
    """Read both Binance CSV layouts: older headerless files and newer headed files."""
    raw = pd.read_csv(
        io.BytesIO(csv_bytes), header=None, names=BINANCE_COLUMNS, dtype=str
    )
    if raw.empty:
        raise ValueError(f"{archive_name}: empty CSV")

    # Binance USD-M daily kline archives may include a column-name row.
    # Since the CSV is read with header=None, that row otherwise looks like
    # an extra 1441st candle. Only discard it when the first field explicitly
    # identifies the known open-time header; never drop arbitrary bad rows.
    first_value = str(raw.iloc[0]["open_time"]).strip().lower()
    if first_value == "open_time":
        raw = raw.iloc[1:].reset_index(drop=True)
    else:
        try:
            pd.to_numeric(raw.iloc[0]["open_time"], errors="raise")
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{archive_name}: unrecognized first CSV row; expected numeric "
                "open_time or an 'open_time' header"
            ) from exc
    return raw


def load_binance_1m(data_dir: Path, symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Load exact [start,end) UTC minutes after SHA-256, ZIP CRC and schema checks."""
    start = pd.Timestamp(start)
    end = pd.Timestamp(end)
    if start.tzinfo is None or end.tzinfo is None:
        raise ValueError("start/end must include UTC timezone information")
    start, end = start.tz_convert("UTC"), end.tz_convert("UTC")
    if start != start.floor("min"):
        raise ValueError("start must be minute-aligned")
    if end <= start or end != end.floor("min"):
        raise ValueError("invalid time window: require minute-aligned end > start")
    if start != start.normalize() + pd.Timedelta(hours=9) or end != end.normalize() + pd.Timedelta(hours=9):
        raise ValueError("this dataset window must start and end at 09:00 UTC")
    if (end - start) % pd.Timedelta(days=1) != pd.Timedelta(0):
        raise ValueError("window must contain a whole number of UTC days")

    chunks = []
    day = start.date()
    last_archive_day = (end - pd.Timedelta(minutes=1)).date()
    while day <= last_archive_day:
        archive, checksum_file = _daily_paths(data_dir, symbol, day)
        if not archive.is_file() or not checksum_file.is_file():
            raise FileNotFoundError(f"missing ZIP or CHECKSUM for {day}: {archive.name}")
        checksum_text = checksum_file.read_text(encoding="utf-8").strip()
        match = re.fullmatch(r"([0-9a-fA-F]{64})\s+(.+)", checksum_text)
        if not match or match.group(2).strip() != archive.name:
            raise ValueError(f"invalid CHECKSUM file for {day}")
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        if digest.lower() != match.group(1).lower():
            raise ValueError(f"SHA-256 mismatch for {archive.name}")

        with zipfile.ZipFile(archive) as zf:
            bad_member = zf.testzip()
            if bad_member is not None:
                raise ValueError(f"ZIP CRC error in {archive.name}: {bad_member}")
            csv_members = [name for name in zf.namelist() if name.lower().endswith(".csv")]
            if len(csv_members) != 1:
                raise ValueError(f"expected exactly one CSV inside {archive.name}")
            raw = _read_kline_csv(zf.read(csv_members[0]), archive.name)
        if raw.empty or len(raw) != 1440:
            raise ValueError(
                f"{archive.name}: expected 1440 one-minute data rows after optional "
                f"header removal, got {len(raw)}"
            )
        raw["open_time"] = pd.to_numeric(raw["open_time"], errors="raise")
        timestamps = pd.DatetimeIndex(pd.to_datetime(raw["open_time"], unit="ms", utc=True), name="timestamp")
        expected = pd.date_range(pd.Timestamp(day, tz="UTC"), periods=1440, freq="min")
        if not timestamps.equals(expected):
            raise ValueError(f"{archive.name}: timestamps are missing, duplicated, or out of order")
        # Convert to NumPy arrays before assigning the DatetimeIndex.
        # Otherwise pandas aligns the Series' RangeIndex against timestamps,
        # producing all-NaN columns.
        chunk = pd.DataFrame({
            "open": pd.to_numeric(raw["open"], errors="raise").to_numpy(),
            "high": pd.to_numeric(raw["high"], errors="raise").to_numpy(),
            "low": pd.to_numeric(raw["low"], errors="raise").to_numpy(),
            "close": pd.to_numeric(raw["close"], errors="raise").to_numpy(),
            "volume": pd.to_numeric(raw["volume"], errors="raise").to_numpy(),
            "turnover": pd.to_numeric(raw["quote_asset_volume"], errors="raise").to_numpy(),
        }, index=pd.DatetimeIndex(timestamps, name="timestamp"))
        chunks.append(chunk)
        day += timedelta(days=1)

    frame = pd.concat(chunks).sort_index()
    frame = frame.loc[(frame.index >= start) & (frame.index < end)]
    expected_index = pd.date_range(start, end, inclusive="left", freq="min")
    if not frame.index.equals(expected_index):
        raise ValueError(
            f"minute timeline mismatch: expected {len(expected_index)} rows, got {len(frame)}"
        )
    numeric = frame[["open", "high", "low", "close", "volume", "turnover"]]
    if not numeric.notna().all().all() or not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("non-finite or missing OHLCV values")
    if (frame["high"] < frame[["open", "close", "low"]].max(axis=1)).any():
        raise ValueError("invalid high values in source candles")
    if (frame["low"] > frame[["open", "close", "high"]].min(axis=1)).any():
        raise ValueError("invalid low values in source candles")
    if (frame[["volume", "turnover"]] < 0).any().any():
        raise ValueError("negative volume or turnover")
    return frame


def aggregate_timeframe(minutes: pd.DataFrame, rule: str, expected_minutes: int) -> pd.DataFrame:
    """Aggregate complete, contiguous minute groups without filling missing bars."""
    grouped = minutes.resample(rule, label="left", closed="left", origin="epoch")
    counts = grouped["close"].count()
    if not (counts == expected_minutes).all():
        raise ValueError(f"incomplete {rule} candles detected")
    result = grouped.agg({
        "open": "first", "high": "max", "low": "min", "close": "last",
        "volume": "sum", "turnover": "sum",
    })
    if result.isna().any().any():
        raise ValueError(f"aggregation produced missing values for {rule}")
    return result


def run(data_dir: Path, symbol: str, start: pd.Timestamp, end: pd.Timestamp, output_dir: Path) -> dict:
    minutes = load_binance_1m(data_dir, symbol, start, end)
    output_dir.mkdir(parents=True, exist_ok=True)
    minutes.to_csv(output_dir / "candles_1m.csv")
    summaries = {}
    for interval, rule, n in (("15m", "15min", 15), ("1h", "1h", 60)):
        candles = aggregate_timeframe(minutes, rule, n)
        expected_rows = len(minutes) // n
        if len(candles) != expected_rows:
            raise ValueError(f"{interval}: expected {expected_rows} bars, got {len(candles)}")
        csv_path = output_dir / f"candles_{interval}.csv"
        candles.to_csv(csv_path, index_label="timestamp")
        candles.attrs["source_file"] = csv_path.name
        manifest = write_csv_study(
            candles, symbol=symbol, interval=interval, output_dir=output_dir / interval
        )
        manifest["input_mode"] = "verified_binance_um_daily_zip"
        manifest["source_exchange"] = "Binance USD-M Futures"
        manifest["source_interval"] = "1m"
        manifest["source_rows"] = int(len(minutes))
        manifest["window_start_inclusive_utc"] = pd.Timestamp(start).tz_convert("UTC").isoformat()
        manifest["window_end_exclusive_utc"] = pd.Timestamp(end).tz_convert("UTC").isoformat()
        (output_dir / interval / "run_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        summaries[interval] = {
            "candles": int(len(candles)),
            "events": int(manifest["event_count"]),
            "output": str(output_dir / interval),
        }
    result = {
        "symbol": symbol,
        "source": "Binance USD-M Futures daily klines",
        "source_interval": "1m",
        "start_inclusive_utc": pd.Timestamp(start).tz_convert("UTC").isoformat(),
        "end_exclusive_utc": pd.Timestamp(end).tz_convert("UTC").isoformat(),
        "minute_rows": int(len(minutes)),
        "timeframes": summaries,
        "sha256_and_zip_crc_verified": True,
    }
    (output_dir / "data_validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--symbol", default="ETHUSDT")
    parser.add_argument("--start-utc", default="2026-11-12T09:00:00Z")
    parser.add_argument("--end-utc", default="2026-12-12T09:00:00Z")
    parser.add_argument("--output", type=Path, default=Path("results/binance_30d"))
    args = parser.parse_args()
    print(json.dumps(run(args.data_dir, args.symbol, pd.Timestamp(args.start_utc),
                         pd.Timestamp(args.end_utc), args.output), indent=2))


if __name__ == "__main__":
    main()
