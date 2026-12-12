import numpy as np
import pandas as pd
import pytest

from cci_divergence.research.run_from_csv import load_ohlcv_csv, write_csv_study


def make_csv(path, n=300):
    timestamps = pd.date_range("2026-01-01", periods=n, freq="15min", tz="UTC")
    close = 100 + np.sin(np.arange(n) / 5) * 3 + np.arange(n) * 0.01
    pd.DataFrame({
        "timestamp": timestamps.astype(str),
        "open": close - 0.1,
        "high": close + 0.5,
        "low": close - 0.5,
        "close": close,
        "volume": np.full(n, 100.0),
    }).to_csv(path, index=False)


def test_load_ohlcv_csv_and_write_outputs(tmp_path):
    source = tmp_path / "candles.csv"
    output = tmp_path / "results"
    make_csv(source)

    frame = load_ohlcv_csv(source)
    assert len(frame) == 300
    assert str(frame.index.tz) == "UTC"
    assert frame.index.is_monotonic_increasing

    manifest = write_csv_study(frame, symbol="ETHUSDT", interval="15m", output_dir=output)
    assert manifest["input_mode"] == "user_supplied_csv"
    assert manifest["integrity"]["rows"] == 300
    for name in (
        "candles.csv", "indicators.csv", "events.csv",
        "cohort_summary.json", "type_summary.json",
        "run_manifest.json", "report.md",
    ):
        assert (output / name).is_file()


def test_load_csv_rejects_unsorted_timestamps(tmp_path):
    source = tmp_path / "unsorted.csv"
    make_csv(source, n=5)
    frame = pd.read_csv(source).iloc[::-1]
    frame.to_csv(source, index=False)
    with pytest.raises(ValueError, match="sorted oldest-first"):
        load_ohlcv_csv(source)


def test_load_csv_requires_timestamp_and_ohlcv_columns(tmp_path):
    source = tmp_path / "bad.csv"
    pd.DataFrame({"open": [1], "close": [1]}).to_csv(source, index=False)
    with pytest.raises(ValueError, match="timestamp"):
        load_ohlcv_csv(source)
