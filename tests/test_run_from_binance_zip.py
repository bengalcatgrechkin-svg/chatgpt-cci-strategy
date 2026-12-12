import hashlib
import io
import zipfile

import pandas as pd
import pytest

from cci_divergence.research.run_from_binance_zip import (
    aggregate_timeframe,
    load_binance_1m,
)


def test_aggregate_complete_minutes_to_15m():
    idx = pd.date_range("2026-11-12T09:00:00Z", periods=30, freq="min")
    frame = pd.DataFrame({
        "open": range(100, 130), "high": range(101, 131),
        "low": range(99, 129), "close": range(100, 130),
        "volume": [1.0] * 30, "turnover": [2.0] * 30,
    }, index=idx)
    result = aggregate_timeframe(frame, "15min", 15)
    assert len(result) == 2
    assert result.iloc[0]["open"] == 100
    assert result.iloc[0]["close"] == 114
    assert result.iloc[0]["volume"] == 15


def test_aggregate_rejects_incomplete_groups():
    idx = pd.date_range("2026-11-12T09:00:00Z", periods=14, freq="min")
    frame = pd.DataFrame({
        "open": [1.0] * 14, "high": [2.0] * 14, "low": [0.5] * 14,
        "close": [1.0] * 14, "volume": [1.0] * 14, "turnover": [2.0] * 14,
    }, index=idx)
    with pytest.raises(ValueError, match="incomplete"):
        aggregate_timeframe(frame, "15min", 15)


def _write_daily_archive(tmp_path, date, *, header):
    day = pd.Timestamp(date, tz="UTC")
    times = pd.date_range(day, periods=1440, freq="min")
    rows = []
    for ts in times:
        rows.append([
            int(ts.timestamp() * 1000), "100", "101", "99", "100.5",
            "2", int(ts.timestamp() * 1000) + 59999, "201", 10,
            "1", "100.5", "0",
        ])
    columns = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_asset_volume", "count", "taker_buy_volume",
        "taker_buy_quote_volume", "ignore",
    ]
    csv_buffer = io.StringIO()
    pd.DataFrame(rows, columns=columns).to_csv(
        csv_buffer, header=header, index=False
    )
    archive = tmp_path / f"ETHUSDT-1m-{date}.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"ETHUSDT-1m-{date}.csv", csv_buffer.getvalue())
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    (tmp_path / f"{archive.name}.CHECKSUM").write_text(
        f"{digest}  {archive.name}\n"
    )


@pytest.mark.parametrize("header", [False, True])
def test_load_binance_zip_checks_checksum_and_exact_utc_window(tmp_path, header):
    # A 09:00-to-09:00 UTC window crosses two calendar-day archives.
    for date in ("2026-11-12", "2026-11-13"):
        _write_daily_archive(tmp_path, date, header=header)

    result = load_binance_1m(
        tmp_path, "ETHUSDT",
        pd.Timestamp("2026-11-12T09:00:00Z"),
        pd.Timestamp("2026-11-13T09:00:00Z"),
    )
    assert len(result) == 1440
    assert result.index[0] == pd.Timestamp("2026-11-12T09:00:00Z")
    assert result.index[-1] == pd.Timestamp("2026-11-13T08:59:00Z")
    assert result["turnover"].iloc[0] == 201


def test_load_binance_zip_rejects_checksum_mismatch(tmp_path):
    archive = tmp_path / "ETHUSDT-1m-2026-11-12.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("candles.csv", "not,used")
    (tmp_path / f"{archive.name}.CHECKSUM").write_text(f"{'0' * 64}  {archive.name}\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_binance_1m(
            tmp_path, "ETHUSDT",
            pd.Timestamp("2026-11-12T09:00:00Z"),
            pd.Timestamp("2026-11-13T09:00:00Z"),
        )
