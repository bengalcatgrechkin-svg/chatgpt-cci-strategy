import json

import pandas as pd
import pytest

from cci_divergence.backtesting.report_e8 import KEY, METRICS, generate


def fixture_run(tmp, name, delta):
    d = tmp / name
    d.mkdir()
    m = dict.fromkeys(
        (
            "symbol",
            "exchange",
            "entry",
            "start_utc",
            "end_exclusive_utc",
            "minutes",
            "earliest_input_utc",
            "funding_events",
            "daily_zip_sha256",
            "funding_zip_sha256",
            "mark_zip_sha256",
            "engine_sha256",
            "runner_sha256",
        ),
        1,
    )
    m.update(
        configurations=2, settings_example={"maker_bps": 2, "taker_bps": 5 + delta, "slip_bps": 2}
    )
    (d / "manifest.json").write_text(json.dumps(m))
    metrics, trades = [], []
    for ledger in ("margin_constrained", "diagnostic"):
        for execution in ("market", "near_limit"):
            pnl = (2 if execution == "market" else 5) - delta
            k = dict(zip(KEY, ("15m", 20, "hidden_bearish", 2, execution, "atr", ledger)))
            row = dict.fromkeys(METRICS, 1) | {"first_margin_block": None, "net_pnl": pnl}
            metrics.append(k | row)
            trades.append(
                k
                | {
                    "signal_key": "same",
                    "entry_utc": "2026-11-02T10:15:00Z",
                    "net_pnl": pnl,
                    "fees": 0.3,
                    "funding": 0,
                    "slippage": 0,
                    "reason": "target",
                    "holding_minutes": 5,
                    "ambiguous": False,
                }
            )
    pd.DataFrame(metrics).to_csv(d / "metrics.csv", index=False)
    pd.DataFrame(trades).to_csv(d / "trades.csv", index=False)
    return d


def test_report_pairs_only_matching_signal_and_excludes_diagnostic_from_weekly(tmp_path):
    b = fixture_run(tmp_path, "base", 0)
    s = fixture_run(tmp_path, "stress", 1)
    out = tmp_path / "report"
    generate(b, s, out, 1)
    comp = pd.read_csv(out / "comparison.csv")
    assert len(comp) == 4 and set(comp.stress_delta) == {-1}
    assert len(pd.read_csv(out / "weekly_by_configuration.csv")) == 2
    pairs = pd.read_csv(out / "matched_entries.csv")
    assert len(pairs) == 1 and pairs.delta_limit_minus_market.item() == 3
    assert "смещение отбора" in (out / "report.md").read_text()


def test_report_rejects_different_input_history(tmp_path):
    b = fixture_run(tmp_path, "base", 0)
    s = fixture_run(tmp_path, "stress", 1)
    path = s / "manifest.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"mark_zip_sha256": "changed"}))
    with pytest.raises(ValueError, match="identical data"):
        generate(b, s, tmp_path / "report", 1)
