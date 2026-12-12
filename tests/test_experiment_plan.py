import csv
import json
from collections import Counter

import pytest

from cci_divergence.backtesting.experiment_plan import (
    ORIGINAL_ENTRIES,
    build_plan,
    write_plan,
)


def test_full_coverage_and_no_duplicate_ids():
    jobs = build_plan()
    assert len(jobs) == len({j.config_id for j in jobs}) == 3840
    assert len({j.signal_id for j in jobs}) == 96
    assert len({(j.signal_id, j.cci_period, j.timeframe) for j in jobs}) == 768
    assert Counter(j.timeframe for j in jobs) == {"15m": 1920, "1h": 1920}
    assert Counter(j.exit_id for j in jobs) == {"atr": 1536, "pivot_atr": 1536, "hidden_cci": 768}
    for j in jobs:
        if j.exit_id == "hidden_cci":
            assert j.divergence_type.startswith("hidden_")


def test_smoke_is_same_config_subset_not_a_duplicate_catalogue():
    full = build_plan()
    smoke = build_plan("smoke")
    assert len(smoke) == 480
    assert smoke == tuple(j for j in full if j.entry_id == "E8")
    assert full == build_plan()


def test_original_catalog_preserves_distinction():
    assert ORIGINAL_ENTRIES[6][0:3] == ("O7", "divergence_plus_trend_filter", None)
    assert ORIGINAL_ENTRIES[7][0:3] == ("O8", "broken_level_retest", "E7")


def test_cli_artifacts_are_clear_about_not_running_trades(tmp_path):
    plan = write_plan(tmp_path, "smoke")
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert not manifest["trade_simulation"]
    assert manifest["job_count"] == plan["job_count"]
    with (tmp_path / "jobs.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 480
    assert {row["status"] for row in rows} == {"planned_not_trade_ready"}
    assert "pnl" not in rows[0]


def test_unknown_suite_rejected():
    with pytest.raises(ValueError):
        build_plan("missing")
