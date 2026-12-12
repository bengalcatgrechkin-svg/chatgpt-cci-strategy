"""Join frozen V2 rows; compare guards/exits on identical keys, not pooled PnL."""

import argparse
import json
from pathlib import Path

import pandas as pd

from .run_matrix import KEY

FAMILY = KEY[:4]
JOIN = KEY + ["guard"]
NUMS = [
    "trades",
    "net_pnl",
    "drawdown_pct",
    "profit_factor",
    "divergences_detected",
    "eligible_signals",
    "impulse_blocks",
    "final_balance",
    "win_rate_pct",
    "expectancy",
    "fees",
    "funding",
    "slippage",
    "average_win",
    "average_loss",
    "price_pivots",
    "matched_pivots",
    "month_net",
]


def combine(path):
    m = pd.read_csv(path / "metrics.csv")
    ok = m[m.ledger == "margin_constrained"][JOIN + ["scenario"] + NUMS]
    q = (
        ok[ok.scenario == "base"]
        .drop(columns="scenario")
        .merge(
            ok[ok.scenario == "stress"].drop(columns="scenario"),
            on=JOIN,
            validate="one_to_one",
            suffixes=("_base", "_stress"),
        )
    )
    assert len(m) == 36864 and len(q) == 9216
    q["worst_net"] = q[["net_pnl_base", "net_pnl_stress"]].min(axis=1)
    q["min_trades"] = q[["trades_base", "trades_stress"]].min(axis=1)
    return q


def freeze(month, output):
    q = combine(month)
    p = q[(q.guard == "guard") & (q["exit"] != "fixed_atr_control")].copy()
    p["adequate"] = p.min_trades >= 10
    p["positive_adequate"] = p.adequate & (p.worst_net > 0)
    p["active"] = p.min_trades > 0
    r = p.sort_values(
        FAMILY + ["positive_adequate", "adequate", "active", "worst_net", "net_pnl_base"] + KEY[4:],
        ascending=[True] * 4 + [False] * 5 + [True] * 3,
    ).drop_duplicates(FAMILY)
    assert len(r) == 192
    output.mkdir(parents=True, exist_ok=True)
    r.to_csv(output / "frozen_month_representatives.csv", index=False)
    return r


def comparable(q, category, a, b):
    k = [x for x in JOIN if x != category]
    z = q[q[category] == a].merge(
        q[q[category] == b], on=k, suffixes=("_test", "_control"), validate="one_to_one"
    )
    z["delta_stress"] = z.net_pnl_stress_test - z.net_pnl_stress_control
    z["delta_dd_stress"] = z.drawdown_pct_stress_test - z.drawdown_pct_stress_control
    z["delta_trades_stress"] = z.trades_stress_test - z.trades_stress_control
    return z


def summarize(year, r, out):
    q = combine(year)
    q["positive_stress_months"] = q.month_net_stress.map(
        lambda x: sum(v > 0 for v in json.loads(x).values())
    )
    assert q.positive_stress_months.max() <= 12
    q["passes_year"] = (
        (q.min_trades >= 50)
        & (q.worst_net > 0)
        & (q.positive_stress_months >= 7)
        & (q.drawdown_pct_base <= 25)
    )
    q.sort_values("worst_net", ascending=False).to_csv(
        out / "year_all_configurations.csv", index=False
    )
    z = r.merge(q, on=JOIN, suffixes=("_month", "_year"), validate="one_to_one")
    z["validated_historically"] = z.positive_adequate & z.passes_year
    z.to_csv(out / "all_96_v2_by_timeframe.csv", index=False)
    unique = q[q.entry != "E1"]
    base = unique[(unique.guard == "guard") & (unique["exit"] != "fixed_atr_control")].copy()
    base["active"] = base.trades_stress > 0
    base["pass_and_active"] = base.passes_year & base.active
    base["positive_stress"] = base.net_pnl_stress > 0
    for cols, name in [
        (["timeframe", "pivots"], "pivots"),
        (["timeframe", "divergence"], "divergence"),
        (["timeframe", "pivots", "divergence"], "detail"),
    ]:
        base.groupby(cols).agg(
            configurations=("entry", "size"),
            active=("active", "sum"),
            median_trades=("trades_stress", "median"),
            max_trades=("trades_stress", "max"),
            stress_positive=("positive_stress", "sum"),
            annual_pass=("pass_and_active", "sum"),
        ).to_csv(out / f"year_{name}.csv")
    g = comparable(unique, "guard", "guard", "unguarded")
    g.to_csv(out / "year_guard_paired.csv", index=False)
    for model in ["vol_atr", "vol_structure"]:
        comparable(unique, "exit", model, "fixed_atr_control").to_csv(
            out / f"year_exit_{model}_paired.csv", index=False
        )
    month_winners = z[(z.entry != "E1") & z.positive_adequate].sort_values(
        "worst_net_month", ascending=False
    )
    month_winners.to_csv(out / "month_candidates.csv", index=False)
    leaders = base[base.passes_year].sort_values("worst_net", ascending=False)
    leaders.to_csv(out / "year_candidates.csv", index=False)
    return z


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("month", "year", "output"):
        p.add_argument(f"--{k}", type=Path, required=k != "year")
    a = p.parse_args()
    r = freeze(a.month, a.output)
    if a.year:
        summarize(a.year, r, a.output)


if __name__ == "__main__":
    main()
