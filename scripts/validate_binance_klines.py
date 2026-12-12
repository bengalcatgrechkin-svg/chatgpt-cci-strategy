#!/usr/bin/env python3
"""Validate Binance USD-M daily 1m ZIP archives without computing trading signals.

Checks SHA-256 sidecars, ZIP CRC, CSV structure, daily row counts, UTC timestamps,
minute continuity, and basic OHLCV consistency. Uses only the Python standard library.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import sys
import zipfile
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path


UTC = timezone.utc
CHECKSUM_RE = re.compile(r"(?i)\b([0-9a-f]{64})\b")


class ValidationError(Exception):
    """Raised when an input archive fails an integrity check."""


def parse_utc(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid ISO-8601 datetime: {value}") from exc
    if parsed.tzinfo is None:
        raise argparse.ArgumentTypeError("datetime must include a timezone, preferably Z")
    parsed = parsed.astimezone(UTC)
    if parsed.second or parsed.microsecond:
        raise argparse.ArgumentTypeError("datetime must be aligned to a whole minute")
    return parsed


def checksum_sidecar(zip_path: Path) -> Path:
    candidates = [
        zip_path.with_name(zip_path.name + ".CHECKSUM"),
        zip_path.with_name(zip_path.name + ".checksum"),
        zip_path.with_suffix(".CHECKSUM"),
        zip_path.with_suffix(".checksum"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise ValidationError(f"missing checksum sidecar for {zip_path.name}")


def read_expected_sha256(sidecar: Path) -> str:
    content = sidecar.read_text(encoding="utf-8-sig")
    match = CHECKSUM_RE.search(content)
    if not match:
        raise ValidationError(f"no 64-character SHA-256 digest found in {sidecar.name}")
    return match.group(1).lower()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_daily_csv(archive: zipfile.ZipFile, archive_name: str, expected_day: date) -> list[int]:
    csv_members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
    if len(csv_members) != 1:
        raise ValidationError(
            f"{archive_name}: expected exactly one CSV member, found {len(csv_members)}"
        )

    timestamps: list[int] = []
    with archive.open(csv_members[0], "r") as raw:
        text_stream = io.TextIOWrapper(raw, encoding="utf-8-sig", newline="")
        reader = csv.reader(text_stream)
        for line_number, row in enumerate(reader, start=1):
            if not row or all(not cell.strip() for cell in row):
                raise ValidationError(f"{archive_name}: blank CSV row at line {line_number}")
            if line_number == 1 and row[0].strip().lower() in {"open_time", "open time"}:
                continue
            if len(row) != 12:
                raise ValidationError(
                    f"{archive_name}: line {line_number}: expected 12 columns, got {len(row)}"
                )
            try:
                timestamp = int(row[0])
                values = [float(row[index]) for index in range(1, 6)]
            except (ValueError, IndexError) as exc:
                raise ValidationError(
                    f"{archive_name}: invalid numeric value at line {line_number}"
                ) from exc

            open_price, high_price, low_price, close_price, volume = values
            if not all(math.isfinite(value) for value in values):
                raise ValidationError(f"{archive_name}: non-finite OHLCV value at line {line_number}")
            if min(open_price, high_price, low_price, close_price) <= 0 or volume < 0:
                raise ValidationError(f"{archive_name}: invalid OHLCV sign at line {line_number}")
            if high_price < max(open_price, close_price, low_price):
                raise ValidationError(f"{archive_name}: inconsistent high at line {line_number}")
            if low_price > min(open_price, close_price, high_price):
                raise ValidationError(f"{archive_name}: inconsistent low at line {line_number}")

            expected_ms = int(datetime.combine(expected_day, time.min, UTC).timestamp() * 1000)
            if datetime.fromtimestamp(timestamp / 1000, UTC).date() != expected_day:
                raise ValidationError(
                    f"{archive_name}: timestamp on line {line_number} is outside {expected_day}"
                )
            if timestamp < expected_ms:
                raise ValidationError(f"{archive_name}: timestamp precedes expected day")
            timestamps.append(timestamp)

    if len(timestamps) != 1440:
        raise ValidationError(
            f"{archive_name}: expected 1440 one-minute rows, got {len(timestamps)}"
        )
    day_start_ms = int(datetime.combine(expected_day, time.min, UTC).timestamp() * 1000)
    expected_timestamps = [day_start_ms + minute * 60_000 for minute in range(1440)]
    if timestamps != expected_timestamps:
        for index, (actual, expected) in enumerate(zip(timestamps, expected_timestamps), start=1):
            if actual != expected:
                raise ValidationError(
                    f"{archive_name}: timestamp mismatch at data row {index}; "
                    f"expected {expected}, got {actual}"
                )
        raise ValidationError(f"{archive_name}: timestamps are not exactly one-minute continuous")
    return timestamps


def validate(args: argparse.Namespace) -> dict:
    data_dir: Path = args.data_dir
    if not data_dir.is_dir():
        raise ValidationError(f"data directory does not exist: {data_dir}")
    if args.end_utc <= args.start_utc:
        raise ValidationError("--end-utc must be later than --start-utc")

    first_day = args.start_utc.date()
    last_day = args.end_utc.date()
    archive_days: list[date] = []
    current = first_day
    while current <= last_day:
        archive_days.append(current)
        current += timedelta(days=1)

    all_timestamps: list[int] = []
    archive_results = []
    for day in archive_days:
        filename = f"{args.symbol}-1m-{day.isoformat()}.zip"
        zip_path = data_dir / filename
        if not zip_path.is_file():
            raise ValidationError(f"missing ZIP archive: {filename}")

        sidecar = checksum_sidecar(zip_path)
        expected_hash = read_expected_sha256(sidecar)
        actual_hash = sha256_file(zip_path)
        if actual_hash != expected_hash:
            raise ValidationError(
                f"{filename}: SHA-256 mismatch (expected {expected_hash}, got {actual_hash})"
            )

        try:
            with zipfile.ZipFile(zip_path) as archive:
                corrupt_member = archive.testzip()
                if corrupt_member is not None:
                    raise ValidationError(
                        f"{filename}: ZIP CRC failure in member {corrupt_member}"
                    )
                day_timestamps = parse_daily_csv(archive, filename, day)
        except zipfile.BadZipFile as exc:
            raise ValidationError(f"{filename}: invalid ZIP archive") from exc

        all_timestamps.extend(day_timestamps)
        archive_results.append({
            "date": day.isoformat(),
            "zip": filename,
            "checksum": sidecar.name,
            "sha256": actual_hash,
            "rows": len(day_timestamps),
            "zip_crc": "ok",
            "timestamps": "continuous",
            "ohlcv": "valid",
        })

    for previous, current_ts in zip(all_timestamps, all_timestamps[1:]):
        if current_ts - previous != 60_000:
            raise ValidationError(
                "gap or duplicate across daily archives: "
                f"{previous} -> {current_ts}"
            )

    start_ms = int(args.start_utc.timestamp() * 1000)
    end_ms = int(args.end_utc.timestamp() * 1000)
    window_rows = sum(start_ms <= ts < end_ms for ts in all_timestamps)
    expected_window_rows = int((args.end_utc - args.start_utc).total_seconds() // 60)
    if window_rows != expected_window_rows:
        raise ValidationError(
            f"requested interval contains {window_rows} rows; "
            f"expected {expected_window_rows}"
        )

    return {
        "status": "passed",
        "symbol": args.symbol,
        "interval": "1m",
        "archive_days": len(archive_results),
        "archives": archive_results,
        "full_daily_archive_rows": len(all_timestamps),
        "window_start_utc": args.start_utc.isoformat().replace("+00:00", "Z"),
        "window_end_utc_exclusive": args.end_utc.isoformat().replace("+00:00", "Z"),
        "window_rows": window_rows,
        "checks": {
            "sha256": "passed",
            "zip_crc": "passed",
            "daily_row_count_1440": "passed",
            "minute_timestamp_continuity": "passed",
            "no_duplicates_or_gaps": "passed",
            "ohlcv_basic_consistency": "passed",
        },
        "note": "Integrity validation only; no indicators, signals, or trading analysis were computed.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--symbol", default="ETHUSDT")
    parser.add_argument("--start-utc", type=parse_utc, default=parse_utc("2026-11-12T09:00:00Z"))
    parser.add_argument("--end-utc", type=parse_utc, default=parse_utc("2026-12-11T09:00:00Z"))
    parser.add_argument("--report", type=Path, help="optional path for a JSON report")
    args = parser.parse_args()

    try:
        report = validate(args)
    except (ValidationError, OSError, UnicodeError) as exc:
        print(f"VALIDATION FAILED: {exc}", file=sys.stderr)
        return 1

    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered + "\n", encoding="utf-8")
        print(f"Report written to {args.report}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
