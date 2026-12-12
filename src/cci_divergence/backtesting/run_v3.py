"""V3 cost-aware placement and fixed-recipe comparisons; no exchange actions."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from cci_divergence.research.event_study import CCI_PERIODS
from cci_divergence.signals.divergences import DIVERGENCE_TYPES

from .engine import OrderPolicy, Settings, cost_target_share, run_backtest
from .exits import ExitConfig
from .run_e8 import _archive, _bars, _metrics
from .run_matrix import ENTRIES, KEY, SCENARIOS, load, read_bars
from .run_matrix_v2 import build_signal_sets, exit_for
from .volatility_v2 import minute_impulse

MAIN = ("15m", "hidden_bearish", 2, 14, "near_limit", "vol_structure")
COMP = ("1h", "hidden_bearish", 2, 30, "near_limit", "vol_structure")
LEADER = ("15m", "regular_bearish", 2, 30, "market", "vol_structure")
GATE = 0.20


def load_window(a):
    if a.window in ("year", "month"):
        h, ix, mark, funding, info = load(a)
        return h, ix, mark, funding, info | {"funding_verified": True}
    earlier = a.window == "earlier"
    start, end = (
        pd.Timestamp(s, tz="UTC")
        for s in (("2025-05-01", "2025-10-01") if earlier else ("2026-12-01", "2026-12-11"))
    )
    warm = start - pd.Timedelta(days=14)
    ix = pd.date_range(start, end, freq="min", inclusive="left")
    whole = pd.date_range(warm, end, freq="min", inclusive="left")
    source = a.extra_data / a.window
    evidence = []

    def arch(p):
        evidence.append((p.name, p.parent.name, Path(str(p) + ".CHECKSUM").read_text().split()[0]))
        return _archive(p)

    def bars(kind, periods, index):
        return read_bars(
            pd.concat(
                [arch(source / kind / f"ETHUSDT-1m-{t}.zip") for t in periods], ignore_index=True
            ),
            index,
            kind,
        )

    if earlier:
        h = bars("klines", [f"2025-{i:02d}" for i in range(4, 10)], whole)
        ticks = [f"2025-{i:02d}" for i in range(5, 10)]
        marks = bars("markPriceKlines", ticks, ix)
        fs = pd.concat(
            [arch(source / "fundingRate" / f"ETHUSDT-fundingRate-{m}.zip") for m in ticks],
            ignore_index=True,
        )
        times = pd.DatetimeIndex(pd.to_datetime(fs.calc_time, unit="ms", utc=True))
        rounded = times.round("min")
        assert rounded.is_unique and (abs(times - rounded) <= pd.Timedelta(seconds=5)).all()
        fs = (
            fs.assign(time=rounded)
            .set_index("time")
            .sort_index()
            .loc[start : end - pd.Timedelta(minutes=1)]
        )
        fidx = pd.date_range(start, end, freq="8h", inclusive="left")
        assert (
            fs.index.equals(fidx)
            and (fs.funding_interval_hours == 8).all()
            and np.isfinite(fs.last_funding_rate).all()
        )
        funding = {
            int(i): (float(r), None) for i, r in zip(ix.get_indexer(fidx), fs.last_funding_rate)
        }
    else:
        # Use only November history up to the first December minute for warmup.
        _, warm_ix, _, _, _ = load(
            argparse.Namespace(window="month", year_data=a.year_data, month_data=a.month_data)
        )
        from cci_divergence.research.run_from_binance_zip import load_binance_1m

        assert warm_ix[-1] + pd.Timedelta(minutes=1) == start
        warm_h = load_binance_1m(a.month_data, "ETHUSDT", warm, start)
        for day in pd.date_range(warm, start, freq="D", inclusive="left"):
            p = a.month_data / f"ETHUSDT-1m-{day:%Y-%m-%d}.zip"
            evidence.append(
                (p.name, p.parent.name, Path(str(p) + ".CHECKSUM").read_text().split()[0])
            )
        ticks = [f"2026-12-{i:02d}" for i in range(1, 11)]
        h = pd.concat([warm_h, bars("klines", ticks, ix)[warm_h.columns]])
        marks = bars("markPriceKlines", ticks, ix)
        funding = {}
    assert h.index.equals(whole) and marks.index.equals(ix)
    return (
        h,
        ix,
        _bars(marks),
        funding,
        {
            "start": start.isoformat(),
            "end": end.isoformat(),
            "warmup": warm.isoformat(),
            "minutes": len(ix),
            "funding_events": len(funding) if earlier else None,
            "funding_verified": earlier,
            "sources": evidence,
        },
    )


def no_fee_pnl(trade, settings):
    """Same fills and observed funding; recompute isolated-loss cap excluding fees."""
    executed = trade["gross_pnl"] - trade["slippage"]
    before_cap = executed + trade["funding"]
    return max(before_cap, -settings.margin)


def family_tag(recipe):
    return (
        "primary"
        if recipe == MAIN
        else "hourly_control"
        if recipe == COMP
        else "november_leader"
        if recipe == LEADER
        else "grid"
    )


def run(a):
    h, index, marks, funding, info = load_window(a)
    bars = _bars(h.loc[index[0] :])
    _, halted = minute_impulse(h)
    blocked = frozenset(map(int, np.flatnonzero(halted.reindex(index).to_numpy())))
    ix8 = {int(i) for i, t in enumerate(index) if t.minute == 0 and t.hour % 8 == 0}
    out = a.output / a.window
    out.mkdir(parents=True, exist_ok=True)
    info |= {
        "window": a.window,
        "grid": a.grid,
        "limits": {"cost_gate": GATE},
        "windows_without_funding": ["december"],
    }
    (out / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    metrics = []
    with (
        gzip.open(out / "frozen_trades.csv.gz", "wt", newline="", compresslevel=3) as ts,
        open("/dev/null", "w") as audit,
    ):
        writer = None
        for tf in [15, 60]:
            label = "15m" if tf == 15 else "1h"
            for period, groups, meta, counts, closes, _ in build_signal_sets(h, index, tf, audit):
                assert period in CCI_PERIODS
                configs = product(
                    DIVERGENCE_TYPES,
                    (2, 3, 4),
                    ("market", "near_limit"),
                    ("vol_structure", "fixed_atr_control"),
                )
                for div, pivots, exe, model in configs:
                    tag = family_tag((label, div, pivots, period, exe, model))
                    if not a.grid and tag == "grid":
                        continue
                    for use_guard, gate, (scenario, bp) in product(
                        (True, False), (False, True), SCENARIOS.items()
                    ):
                        s = Settings(
                            tf,
                            ExitConfig("atr"),
                            exe,
                            maker_bps=bp[0],
                            taker_bps=bp[1],
                            slip_bps=bp[2],
                        )
                        alias = None
                        seq = ENTRIES if a.grid else ("E3", "E8") if tag == "primary" else ("E8",)
                        for entry in seq:
                            if entry == "E8" and alias is not None and tag == "grid":
                                metrics.append(alias | {"entry": "E8"})
                                continue
                            picks = groups[entry, div, pivots]
                            policies = {}
                            for x in picks:
                                v, burst, *_ = meta[x.key]
                                policies[x.key] = OrderPolicy(
                                    exit_for(model, v),
                                    v.limit_atr,
                                    v.ttl,
                                    "impulse_adverse_burst" if use_guard and burst else None,
                                    cost_target_share_cap=GATE if gate else None,
                                )
                            r = run_backtest(
                                bars,
                                picks,
                                closes,
                                s,
                                funding=funding,
                                constraint=True,
                                mark_bars=marks,
                                keep_equity=False,
                                order_policies=policies,
                                blocked_minutes=blocked if use_guard else frozenset(),
                            )
                            stats = _metrics(r, s)
                            attrs = dict(
                                zip(KEY, (label, entry, div, pivots, period, exe, model))
                            ) | {
                                "frozen_group": tag,
                                "impulse_guard": use_guard,
                                "cost_gate": gate,
                                "scenario": scenario,
                            }
                            net_month = defaultdict(float)
                            fee_changes = []
                            crossings = 0
                            for t in r["trades"]:
                                i, j = t["entry_minute"], t["exit_minute"]
                                hits = sum(
                                    k in ix8 for k in range(((i // 480) + 1) * 480, j + 1, 480)
                                )  # all windows start at 00 UTC
                                crossings += hits
                                stamp = index[j]
                                net_month[str(stamp)[:7]] += t["net_pnl"]
                                nf = no_fee_pnl(t, s)
                                fee_changes.append(nf)
                                if tag == "grid" or entry == "E1":
                                    continue
                                data = (
                                    attrs
                                    | t
                                    | {
                                        "no_commission_pnl": nf,
                                        "estimated_stress_cost_share": cost_target_share(
                                            t["entry_price"],
                                            t["target"],
                                            resting=exe == "near_limit",
                                        ),
                                        "funding_slots_crossed": hits,
                                        "entry_utc": index[i].isoformat(),
                                        "exit_utc": stamp.isoformat(),
                                    }
                                )
                                if writer is None:
                                    writer = csv.DictWriter(ts, data.keys())
                                    writer.writeheader()
                                writer.writerow(data)
                            net = stats["net_pnl"]
                            gross = stats["gross_pnl"]
                            no_fee = sum(fee_changes)
                            reason_counts = json.loads(stats["attempt_reasons"])
                            row = (
                                attrs
                                | stats
                                | {
                                    "no_commission_pnl": no_fee,
                                    "gross_growth_pct": 100 * gross / s.start,
                                    "no_commission_growth_pct": 100 * no_fee / s.start,
                                    "net_growth_pct": 100 * net / s.start,
                                    "funding_slots_crossed": crossings,
                                    "funding_verified": info["funding_verified"],
                                    "cost_rejections": reason_counts.get(
                                        "stress_cost_above_target_budget", 0
                                    ),
                                    "eligible_signals_before_controls": len(picks),
                                    "divergences_detected": counts[div, pivots],
                                    "positive_months": sum(v > 0 for v in net_month.values()),
                                    "month_net": json.dumps(net_month, sort_keys=True),
                                }
                            )
                            metrics.append(row)
                            if entry == "E1":
                                alias = row
                print(a.window, tf, period, len(metrics), flush=True)
    q = pd.DataFrame(metrics)
    assert len(q) == (24576 if a.grid else 32)
    assert not q.duplicated(KEY + ["impulse_guard", "cost_gate", "scenario"]).any()
    assert np.allclose(
        q.net_pnl, q.gross_pnl - q.slippage - q.fees + q.funding + q.isolated_proxy_adjustment
    )
    if a.grid:
        cfg = KEY[:4]
        assert len(q[cfg].drop_duplicates()) == 192
    q.to_csv(out / "metrics.csv", index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--window", choices=["month", "year", "earlier", "december"], required=True)
    p.add_argument("--grid", action="store_true")
    p.add_argument("--month-data", type=Path, default=Path("pilot_data/binance_ethusdt_2026_11"))
    p.add_argument("--year-data", type=Path, default=Path("pilot_data/matrix_year"))
    p.add_argument("--extra-data", type=Path, default=Path("pilot_data/matrix_v3"))
    p.add_argument("--output", type=Path, default=Path("results/e8_matrix_v3"))
    a = p.parse_args()
    if a.grid and a.window in ("earlier", "december"):
        p.error("new windows reserved for frozen recipes")
    run(a)


if __name__ == "__main__":
    main()
