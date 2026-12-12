"""Versioned dry-run matrix. Emitting a job never runs a trade or fetches data."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

from cci_divergence.signals.strategy_matrix import build_initial_matrix

SCHEMA_VERSION = "backtest-plan-v1"
BASE_REVISION = "cd4b230b88ef10ad7b45a21cd4beda1a66fd2d33"
TIMEFRAMES = ("15m", "1h")
CCI_PERIODS = (14, 20, 30, 40)
EXECUTIONS = ("market_next_1m", "near_limit")
CORE_EXITS = ("atr", "pivot_atr")
ORIGINAL_ENTRIES = (
    ("O1", "last_pivot_confirmation", "E1", "Same idea; no retrospective fill"),
    ("O2", "confirmation_candle_close", "E2", "E2 adds directional candle check"),
    ("O3", "local_level_breakout", "E3", "Define and freeze level and expiry"),
    ("O4", "market_structure_shift", "E4", "Define hierarchy of confirmed pivots"),
    ("O5", "cross_configured_cci_level", "E5", "E5 fixes level at zero"),
    ("O6", "cci_leaves_extreme_zone", "E6", "Keep levels explicit"),
    ("O7", "divergence_plus_trend_filter", None, "Filter is a separate axis in repo"),
    ("O8", "broken_level_retest", "E7", "Repo E8 is next-open, not a retest"),
)
EXIT_PARAMETERS = {
    "atr": {"atr_period": 14, "stop_atr": 1.5, "reward_r": 2, "max_bars": 20},
    "pivot_atr": {
        "atr_period": 14,
        "pivot_buffer_atr": 0.25,
        "pivot_min_atr": 1,
        "pivot_max_atr": 2.5,
        "reward_r": 2,
        "max_bars": 20,
    },
    "hidden_cci": {
        "atr_period": 14,
        "stop_atr": 1.5,
        "cci_activation": 100,
        "cci_retrace": 50,
        "max_bars": 20,
    },
}


@dataclass(frozen=True)
class Job:
    config_id: str
    signal_id: str
    timeframe: str
    cci_period: int
    divergence_type: str
    pivot_count: int
    entry_id: str
    execution_id: str
    exit_id: str
    detector_id: str
    queue: str
    status: str


def _stable_id(identity: dict) -> str:
    canon = json.dumps(identity, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return "cfg_" + hashlib.sha256(canon.encode("utf-8")).hexdigest()[:24]


def build_plan(suite: str = "full") -> tuple[Job, ...]:
    """Register the repo families; smoke selects E8 without changing its IDs."""
    if suite not in ("full", "smoke"):
        raise ValueError("suite must be full or smoke")
    jobs = []
    for signal in build_initial_matrix():
        if suite == "smoke" and signal.entry_key != "E8":
            continue
        exits = (
            (*CORE_EXITS, "hidden_cci")
            if signal.divergence_type.startswith("hidden_")
            else (CORE_EXITS)
        )
        for tf, period, execution, exit_id in product(TIMEFRAMES, CCI_PERIODS, EXECUTIONS, exits):
            identity = {
                "signal_id": signal.strategy_id,
                "timeframe": tf,
                "cci_period": period,
                "divergence_type": signal.divergence_type,
                "pivot_count": signal.pivot_count,
                "entry_id": signal.entry_key,
                "execution_id": execution,
                "exit_id": exit_id,
                "detector_id": "repo_strict_price_pivot_sampled_cci_v1",
            }
            recipe = dict(
                identity,
                schema=SCHEMA_VERSION,
                left=3,
                right=3,
                signal_filter="none",
                exit_parameters=EXIT_PARAMETERS[exit_id],
                execution_parameters=(
                    {"earliest": "next_available_minute_open"}
                    if execution == "market_next_1m"
                    else {"offset_atr": None, "expiry_bars": None, "touch_only": False}
                ),
            )
            jobs.append(
                Job(
                    config_id=_stable_id(recipe),
                    **identity,
                    queue="baseline_e8" if signal.entry_key == "E8" else "extend_entries",
                    status="planned_not_trade_ready",
                )
            )
    return tuple(jobs)


def write_plan(output: Path, suite: str) -> dict:
    jobs = build_plan(suite)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "jobs.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(Job.__dataclass_fields__))
        writer.writeheader()
        writer.writerows(asdict(job) for job in jobs)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "base_revision": BASE_REVISION,
        "suite": suite,
        "trade_simulation": False,
        "job_count": len(jobs),
        "signal_variants": len({job.signal_id for job in jobs}),
        "timeframes": TIMEFRAMES,
        "cci_periods": CCI_PERIODS,
        "exit_parameters": EXIT_PARAMETERS,
        "detector_parameters": {"left_bars": 3, "right_bars": 3, "filter": "none"},
        "accounts_planned": {
            "start_usdt": 200,
            "margin_usdt": 50,
            "leverage": 10,
            "nominal_usdt": 500,
            "max_positions_per_job": 1,
            "ledgers": ["margin_constrained", "diagnostic_constant_notional"],
        },
        "limit_parameters": {"offset_atr": None, "expiry_bars": None, "touch_only": False},
        "historical_catalog": [
            {"original_id": key, "condition": condition, "repo_candidate": alias, "note": note}
            for key, condition, alias, note in ORIGINAL_ENTRIES
        ],
        "not_modeled": [
            "fills",
            "fees",
            "funding",
            "slippage",
            "margin",
            "liquidation",
            "PnL",
            "ranking",
        ],
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("smoke", "full"), default="full")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = write_plan(args.output, args.suite)
    print(f"Planned {manifest['job_count']} jobs; no trades simulated.")


if __name__ == "__main__":
    main()
