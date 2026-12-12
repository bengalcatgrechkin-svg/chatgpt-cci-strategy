"""Freeze month representatives, then join the untouched historical year."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .run_matrix import KEY

FAMILY = KEY[:4]


def combine(path, trend="all"):
    m = pd.read_csv(path / "metrics.csv")
    m = m[(m.ledger == "margin_constrained") & (m.trend_filter == trend)]
    b = m[m.scenario == "base"].drop(columns="scenario")
    s = m[m.scenario == "stress"].drop(columns="scenario")
    joined = b.merge(
        s, on=KEY, how="outer", suffixes=("_base", "_stress"), validate="one_to_one", indicator=True
    )
    if (joined["_merge"] != "both").any():
        raise ValueError("scenario coverage mismatch")
    joined = joined.drop(
        columns=[
            "_merge",
            "trend_filter_base",
            "trend_filter_stress",
            "ledger_base",
            "ledger_stress",
        ]
    )
    joined["worst_pnl"] = joined[["net_pnl_base", "net_pnl_stress"]].min(axis=1)
    return joined


def freeze(month, output):
    r = combine(month)
    if len(r) != 3840:
        raise ValueError("matrix coverage mismatch")
    by = r.groupby(FAMILY, sort=False)
    g = by.agg(
        configurations=("net_pnl_base", "count"),
        configs_with_trades=("trades_base", lambda x: sum(x > 0)),
        configs_positive_base=("net_pnl_base", lambda x: sum(x > 0)),
        configs_positive_stress=("net_pnl_stress", lambda x: sum(x > 0)),
        median_configuration_net=("net_pnl_base", "median"),
        total_modelled_trade_rows=("trades_base", "sum"),
    ).reset_index()
    r["month_eligible"] = (r.trades_base >= 10) & (r.trades_stress >= 10)
    r["active"] = (r.trades_base > 0) | (r.trades_stress > 0)
    r = r.sort_values(
        [*FAMILY, "month_eligible", "active", "worst_pnl", "net_pnl_base", *KEY[4:]],
        ascending=[True] * 4 + [False] * 4 + [True] * 3,
    )
    f = r.drop_duplicates(FAMILY).merge(g, on=FAMILY, validate="one_to_one")
    assert len(f) == 192
    output.mkdir(parents=True, exist_ok=True)
    f.to_csv(output / "frozen_month_representatives.csv", index=False)
    return f


def year_join(f, year, output):
    y = combine(year)
    assert len(y) == 3840
    y["positive_stress_months"] = y.month_net_stress.map(
        lambda s: sum(x > 0 for x in json.loads(s).values())
    )
    # Guard against counting a diagnostics ledger or off-window month.
    assert y.positive_stress_months.max() <= 12
    y["passed_year"] = (
        (y.trades_base >= 50)
        & (y.trades_stress >= 50)
        & (y.worst_pnl > 0)
        & (y.positive_stress_months >= 7)
        & (y.drawdown_pct_base <= 25)
    )
    y.to_csv(output / "year_rank_all_configurations.csv", index=False)
    f = f.merge(y, on=KEY, validate="one_to_one", suffixes=("_month", "_year"))
    f["confirmed_candidate"] = f.month_eligible & (f.worst_pnl_month > 0) & f.passed_year
    f["month_vs_year_net_per_trade_stress_delta"] = (
        f.expectancy_stress_year - f.expectancy_stress_month
    )
    f.to_csv(output / "all_96_by_timeframe.csv", index=False)
    canon = f[f.entry != "E1"].copy()
    eligible = canon[canon.month_eligible & (canon.worst_pnl_month > 0)]
    lead = eligible.sort_values(
        ["worst_pnl_month", "net_pnl_base_month", *KEY],
        ascending=[False, False] + [True] * len(KEY),
    )
    lead.groupby("timeframe", sort=False).head(1).to_csv(output / "month_winners.csv", index=False)
    canon[canon.confirmed_candidate].sort_values("worst_pnl_month", ascending=False).to_csv(
        output / "confirmed_candidates.csv", index=False
    )
    return f


def slices(month, year, filters_dir, reps, output):
    comparisons = []
    for window, path in [("month", month), ("year", year)]:
        t = pd.read_csv(
            path / "trades.csv",
            usecols=KEY
            + [
                "scenario",
                "ledger",
                "trend_filter",
                "trend_relation",
                "regime",
                "max_pivots",
                "side",
                "net_pnl",
                "holding_minutes",
                "trigger_delay_bars",
            ],
        )
        t = t[
            (t.ledger == "margin_constrained") & (t.trend_filter == "all") & (t.scenario == "base")
        ]
        # E8 trades stored under the equivalent E1, do not count them twice.
        t.loc[t.entry == "E1", "entry"] = "E8"
        t = t.merge(reps[reps.entry != "E1"][KEY], on=KEY, validate="many_to_one")
        for axes, name in [
            (["timeframe", "divergence", "regime", "trend_relation", "side"], "trend"),
            (["timeframe", "divergence", "pivots", "max_pivots"], "pivot_overlap"),
        ]:
            t.groupby(axes, as_index=False).agg(
                trades=("net_pnl", "size"),
                positive_pct=("net_pnl", lambda x: 100 * (x > 0).mean()),
                mean_net=("net_pnl", "mean"),
                median_net=("net_pnl", "median"),
                median_minutes=("holding_minutes", "median"),
                median_trigger_delay=("trigger_delay_bars", "median"),
            ).to_csv(output / f"{window}_{name}.csv", index=False)
        for relation in ("with", "against"):
            a = combine(filters_dir / window, relation)
            control = combine(path).merge(reps[KEY], on=KEY, validate="one_to_one")
            z = a.merge(control, on=KEY, validate="one_to_one", suffixes=("_filtered", "_control"))
            z["trend_filter"] = relation
            z["window"] = window
            z["net_pnl_base_change"] = z.net_pnl_base_filtered - z.net_pnl_base_control
            z["net_pnl_stress_change"] = z.net_pnl_stress_filtered - z.net_pnl_stress_control
            comparisons.append(z)
    pd.concat(comparisons, ignore_index=True).to_csv(
        output / "trend_filter_matched.csv", index=False
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("output", "month", "year", "filters-dir"):
        p.add_argument(f"--{k}", type=Path, required=k in ("output", "month"))
    a = p.parse_args()
    f = freeze(a.month, a.output)
    if a.year:
        year_join(f, a.year, a.output)
        if a.filters_dir:
            slices(a.month, a.year, a.filters_dir, f, a.output)


if __name__ == "__main__":
    main()
