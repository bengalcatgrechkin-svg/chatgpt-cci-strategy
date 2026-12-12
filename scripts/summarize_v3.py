"""Verify V2 controls then export like-for-like V3 and family accounting tables."""

from pathlib import Path

import numpy as np
import pandas as pd

from cci_divergence.backtesting.run_matrix import KEY

ROOT = Path("results/e8_matrix_v3")
OLD = Path("results/e8_matrix_v2")
OTHER = ["impulse_guard", "cost_gate", "scenario"]
MONEY = [
    "trades",
    "gross_pnl",
    "slippage",
    "funding",
    "fees",
    "no_commission_pnl",
    "net_pnl",
    "gross_growth_pct",
    "no_commission_growth_pct",
    "net_growth_pct",
    "drawdown_pct",
    "positive_months",
    "cost_rejections",
    "funding_slots_crossed",
    "funding_verified",
]


def main():
    favorite = []
    for w in ["month", "year", "earlier", "december"]:
        p = ROOT / w
        q = pd.read_csv(p / "metrics.csv")
        assert len(q) == (24576 if w in ("month", "year") else 32)
        distinct = KEY + OTHER
        assert not q.duplicated(distinct).any()
        t = pd.read_csv(p / "frozen_trades.csv.gz")
        sums = (
            t.groupby(distinct)
            .agg(
                no_fee=("no_commission_pnl", "sum"),
                net=("net_pnl", "sum"),
                trades=("net_pnl", "size"),
            )
            .reset_index()
        )
        f = q[(q.frozen_group != "grid") & (q.entry != "E1")]
        z = f.merge(
            sums, on=distinct, how="left", validate="one_to_one", suffixes=("_cfg", "_file")
        )
        assert np.allclose(z.net_pnl, z.net.fillna(0)) and np.allclose(
            z.no_commission_pnl, z.no_fee.fillna(0)
        )
        assert (z.trades_cfg == z.trades_file.fillna(0)).all()
        favorite.append(f[["frozen_group"] + distinct + MONEY].assign(window=w))
        assert (t.loc[t.cost_gate, "estimated_stress_cost_share"] <= 0.20 + 1e-10).all()
        if w in ("month", "year"):
            v = pd.read_csv(OLD / w / "metrics.csv")
            v = v[v.ledger == "margin_constrained"].copy()
            v["impulse_guard"] = v.guard == "guard"
            k = KEY + ["impulse_guard", "scenario"]
            u = q[~q.cost_gate].merge(v, on=k, validate="one_to_one", suffixes=("_v3", "_v2"))
            assert len(u) == 12288
            for field in (
                "trades",
                "net_pnl",
                "gross_pnl",
                "slippage",
                "funding",
                "fees",
                "drawdown_pct",
            ):
                assert np.allclose(u[f"{field}_v3"], u[f"{field}_v2"], rtol=0, atol=1e-8), field
            q_stress = q[q.scenario == "stress"]
            by = KEY[:4] + ["impulse_guard", "cost_gate"]
            q_stress.groupby(by).agg(
                configs=("entry", "size"),
                active=("trades", lambda x: sum(x > 0)),
                positive_net=("net_pnl", lambda x: sum(x > 0)),
                median_trades=("trades", "median"),
                median_gross=("gross_pnl", "median"),
                median_no_commission=("no_commission_pnl", "median"),
                median_net=("net_pnl", "median"),
            ).reset_index().to_csv(p / "families_96x2.csv", index=False)
            a = q_stress[q_stress.cost_gate].merge(
                q_stress[~q_stress.cost_gate],
                on=k,
                suffixes=("_gated", "_control"),
                validate="one_to_one",
            )
            for v in [
                "trades",
                "no_commission_pnl",
                "gross_pnl",
                "net_pnl",
                "expectancy",
                "drawdown_pct",
            ]:
                a[f"delta_{v}"] = a[f"{v}_gated"] - a[f"{v}_control"]
            a.to_csv(p / "cost_gate_pairs.csv", index=False)
            shortlist = q[~q.cost_gate & q.entry.ne("E1")]
            keys = KEY + ["impulse_guard"]
            r = shortlist[shortlist.scenario == "base"].merge(
                shortlist[shortlist.scenario == "stress"], on=keys, suffixes=("_base", "_stress")
            )
            if w == "year":
                passes = r[
                    (r.trades_base >= 50)
                    & (r.trades_stress >= 50)
                    & (r.net_pnl_base > 0)
                    & (r.net_pnl_stress > 0)
                    & (r.positive_months_stress >= 7)
                    & (r.drawdown_pct_base <= 25)
                ]
                passes = passes.assign(
                    worst_net=passes[["net_pnl_base", "net_pnl_stress"]].min(axis=1)
                ).sort_values("worst_net", ascending=False)
                passes[keys + [f"{m}_{sc}" for sc in ["base", "stress"] for m in MONEY]].to_csv(
                    p / "historical_candidates.csv", index=False
                )
                for arm in [False, True]:
                    g = a[
                        (a.impulse_guard == arm)
                        & (a.entry != "E1")
                        & (a.trades_gated >= 10)
                        & (a.trades_control >= 10)
                    ]
                    print(
                        "cost pairs year arm",
                        arm,
                        len(g),
                        "positive net delta",
                        int((g.delta_net_pnl > 1e-8).sum()),
                        "negative",
                        int((g.delta_net_pnl < -1e-8).sum()),
                        "median delta",
                        g.delta_net_pnl.median(),
                        "median delta expectancy",
                        g.delta_expectancy.median(),
                    )
        print(w, "verified", len(q), "metric rows", len(t), "named trade rows")
    b = pd.concat(favorite, ignore_index=True)
    b.to_csv(ROOT / "frozen_comparison.csv", index=False)
    cols = ["window", "frozen_group", "entry", "cost_gate"] + MONEY
    print(b[(b.scenario == "stress") & ~b.impulse_guard][cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
