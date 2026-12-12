"""Run 96 V2 CCI families per timeframe, paired shock controls and exit ablation."""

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

from cci_divergence.indicators.cci import calculate_cci
from cci_divergence.research.event_study import CCI_PERIODS, _atr
from cci_divergence.research.run_from_binance_zip import aggregate_timeframe
from cci_divergence.signals.divergences import DIVERGENCE_TYPES
from cci_divergence.signals.matched_pivots import (
    match_pivots,
    matched_divergences,
    oscillator_pivots,
)
from cci_divergence.signals.pivots import find_confirmed_pivots

from .engine import OrderPolicy, Settings, Signal, run_backtest
from .entry_rules import decision_indices
from .exits import ExitConfig
from .run_e8 import _bars, _metrics
from .run_matrix import ENTRIES, KEY, SCENARIOS, load
from .volatility_v2 import adverse_burst, minute_impulse, regime

ARMS = ("guard", "unguarded")
EXITS = ("vol_atr", "vol_structure", "fixed_atr_control")
IMPULSE_REASONS = ("impulse_at_decision", "impulse_adverse_burst", "impulse_pending_cancelled")


def exit_for(model, v):
    if model == "fixed_atr_control":
        return ExitConfig("atr")
    if model == "vol_atr":
        return ExitConfig("atr", max_bars=v.max_bars, stop_atr=v.stop_atr, reward_r=v.reward)
    if model == "vol_structure":
        return ExitConfig(
            "pivot_atr",
            max_bars=v.max_bars,
            reward_r=v.reward,
            pivot_min_atr=v.structural_floor_atr,
            pivot_buffer_atr=v.structural_buffer_atr,
            pivot_max_atr=3.0,
        )
    raise ValueError(model)


def utc(index, i):
    return index[i].isoformat()


def write_row(file, writer, row):
    if writer is None:
        writer = csv.DictWriter(file, row.keys())
        if file.tell() == 0:
            writer.writeheader()
    writer.writerow(row)
    return writer


def build_signal_sets(history, index, tf, setup_file):
    frame = aggregate_timeframe(history, f"{tf}min", tf)
    o, h, l, c = (frame[k].to_numpy() for k in ("open", "high", "low", "close"))
    av = _atr(frame)
    atr = av.to_numpy()
    ratio = (av / av.shift(1).rolling(96).median()).to_numpy()
    pivots = find_confirmed_pivots(h, l)
    opposites = {
        k: tuple(zip(*[(x.confirmation_index, x.price) for x in pivots if x.kind == k])) or ((), ())
        for k in ("high", "low")
    }
    bar_closes = frame.index + pd.Timedelta(minutes=tf)
    offsets = ((bar_closes - index[0]) // pd.Timedelta(minutes=1)).to_numpy()
    writer = None
    label = "15m" if tf == 15 else "1h"
    for period in CCI_PERIODS:
        cci = calculate_cci(frame.high, frame.low, frame.close, period).to_numpy()
        matched = match_pivots(pivots, oscillator_pivots(cci), as_of=len(frame) - 1)
        matches_in_window = [m for m in matched if 0 <= offsets[m.known_at] < len(index)]
        counts = defaultdict(int)
        groups, meta = defaultdict(list), {}
        closes = {
            int(i): (float(a), float(b)) for i, a, b in zip(offsets, c, cci) if 0 <= i < len(index)
        }
        for item in matched_divergences(matched):
            d = item.event
            j = d.confirmation_index
            if not 0 <= offsets[j] < len(index):
                continue
            suffix = (d.divergence_type, d.pivot_count)
            counts[suffix] += 1
            opt = opposites["high" if d.side == "long" else "low"]
            found = decision_indices(d, o, h, l, c, cci, atr, opt)
            k = d.pivot_indices[-1]
            is_long = d.side == "long"
            ids = ":".join(map(str, d.pivot_indices))
            base = {
                "timeframe": label,
                "divergence": d.divergence_type,
                "pivots": d.pivot_count,
                "cci_period": period,
                "price_pivot_opens_utc": ";".join(
                    frame.index[i].isoformat() for i in d.pivot_indices
                ),
                "cci_pivot_opens_utc": ";".join(
                    frame.index[i].isoformat() for i in item.oscillator_indices
                ),
                "price_values": json.dumps(d.price_values),
                "cci_values": json.dumps(d.cci_values),
                "known_utc": bar_closes[j].isoformat(),
            }
            for e in ENTRIES:
                t = found.get(e)
                status, key, r, microguard = "", "", None, False
                if t is None or offsets[t] >= len(index):
                    status = "no_trigger_in_window"
                else:
                    v = regime(ratio[t])
                    if not v:
                        status = "volatility_history_unavailable"
                    elif (
                        min(l[k + 1 : t + 1]) < d.price_values[-1]
                        if is_long
                        else max(h[k + 1 : t + 1]) > d.price_values[-1]
                    ):
                        status = "pivot_broken_before_decision"
                    else:
                        key = f"{d.divergence_type}:{d.pivot_count}:{ids}:{offsets[t]}"
                        r = v.name
                        microguard = bool(adverse_burst(c, atr, t, d.side))
                        groups[e, *suffix].append(
                            Signal(
                                key,
                                int(offsets[t]),
                                d.side,
                                float(c[t]),
                                float(atr[t]),
                                d.price_values[-1],
                                d.cci_values[-1],
                                d.divergence_type.startswith("hidden_"),
                            )
                        )
                        meta[key] = (v, microguard, item, t - j, float(ratio[t]))
                        status = "eligible_before_execution"
                writer = write_row(
                    setup_file,
                    writer,
                    base
                    | {
                        "entry": e,
                        "trigger_utc": bar_closes[t].isoformat() if t is not None else "",
                        "signal_key": key,
                        "status": status,
                        "vol_regime": r,
                        "adverse_burst": microguard,
                    },
                )
        yield (
            period,
            groups,
            meta,
            counts,
            closes,
            (len(matches_in_window), sum(m.oscillator is not None for m in matches_in_window)),
        )


def run(args):
    history, index, marks, funding, info = load(args)
    bars = _bars(history.loc[index[0] :])
    shocks, halted = minute_impulse(history)
    blocked = frozenset(map(int, np.flatnonzero(halted.reindex(index).to_numpy())))
    metrics = []
    args.output.mkdir(parents=True, exist_ok=True)
    info.update(
        {
            "version": "2",
            "impulse_known_events": int(shocks.reindex(index).sum()),
            "blocked_minutes": len(blocked),
            "arms": ARMS,
            "exits": EXITS,
            "artifact_aliases": {
                "trades": "E8 stored as E1; no duplicate diagnostic rows unless margin bound applied"
            },
        }
    )
    (args.output / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    pd.DataFrame({"minute_utc": index[shocks.reindex(index).to_numpy()]}).to_csv(
        args.output / "impulse_events.csv", index=False
    )
    with (
        gzip.open(args.output / "trades.csv.gz", "wt", newline="", compresslevel=2) as ts,
        gzip.open(args.output / "setup_audit.csv.gz", "wt", newline="", compresslevel=2) as st,
    ):
        writer = None
        for tf in (15, 60):
            label = "15m" if tf == 15 else "1h"
            for period, groups, meta, counts, closes, match_counts in build_signal_sets(
                history, index, tf, st
            ):
                for div, pivots, exe, model, arm, (sc, bp) in product(
                    DIVERGENCE_TYPES,
                    (2, 3, 4),
                    ("market", "near_limit"),
                    EXITS,
                    ARMS,
                    SCENARIOS.items(),
                ):
                    settings = Settings(
                        tf, ExitConfig("atr"), exe, maker_bps=bp[0], taker_bps=bp[1], slip_bps=bp[2]
                    )
                    e1 = {}
                    for e in ENTRIES:
                        picks = groups[e, div, pivots]
                        attrs = dict(zip(KEY, (label, e, div, pivots, period, exe, model))) | {
                            "guard": arm,
                            "scenario": sc,
                        }
                        policies = {}
                        if e != "E8":
                            for sig in picks:
                                v, burst, _, _, _ = meta[sig.key]
                                policies[sig.key] = OrderPolicy(
                                    exit_for(model, v),
                                    v.limit_atr,
                                    v.ttl,
                                    "impulse_adverse_burst" if arm == "guard" and burst else None,
                                )
                        r = None
                        for constrained in (True, False):
                            ledger = "margin_constrained" if constrained else "diagnostic"
                            if e == "E8":
                                metrics.append(e1[ledger] | {"entry": "E8"})
                                continue
                            reused = (
                                not constrained
                                and r is not None
                                and r["first_margin_block"] is None
                            )
                            if not reused:
                                r = run_backtest(
                                    bars,
                                    picks,
                                    closes,
                                    settings,
                                    funding=funding,
                                    constraint=constrained,
                                    mark_bars=marks,
                                    keep_equity=False,
                                    order_policies=policies,
                                    blocked_minutes=blocked if arm == "guard" else frozenset(),
                                )
                            stats = _metrics(r, settings)
                            by_month = defaultdict(float)
                            trigger_counts = defaultdict(int)
                            outcome_count = json.loads(stats["attempt_reasons"])
                            for trade in r["trades"]:
                                m = str(index[trade["exit_minute"]])[:7]
                                by_month[m] += trade["net_pnl"]
                                v, _, item, delay, vr = meta[trade["signal_key"]]
                                trigger_counts[v.name] += 1
                                if reused:
                                    continue
                                row = (
                                    attrs
                                    | {"ledger": ledger}
                                    | trade
                                    | {
                                        "vol_regime": v.name,
                                        "vol_ratio": vr,
                                        "trigger_delay_bars": delay,
                                        "risk_usdt": abs(trade["entry_price"] - trade["stop"])
                                        * trade["quantity"],
                                        "planned_reward_r": policies[
                                            trade["signal_key"]
                                        ].exit.reward_r,
                                        "decision_utc": utc(index, trade["signal_minute"]),
                                        "entry_utc": utc(index, trade["entry_minute"]),
                                        "exit_utc": utc(index, trade["exit_minute"]),
                                        "exit_month": m,
                                        "cci_pivot_count": len(item.oscillator_indices),
                                    }
                                )
                                writer = write_row(ts, writer, row)
                            row = (
                                attrs
                                | {"ledger": ledger}
                                | stats
                                | {
                                    "divergences_detected": counts[div, pivots],
                                    "eligible_signals": len(picks),
                                    "price_pivots": match_counts[0],
                                    "matched_pivots": match_counts[1],
                                    "impulse_blocks": sum(
                                        outcome_count.get(k, 0) for k in IMPULSE_REASONS
                                    ),
                                    "month_net": json.dumps(by_month, sort_keys=True),
                                    "trade_regimes": json.dumps(trigger_counts),
                                }
                            )
                            metrics.append(row)
                            if e == "E1":
                                e1[ledger] = row
                print(f"{args.window} {label} CCI={period}: {len(metrics)} rows", flush=True)
    df = pd.DataFrame(metrics)
    assert len(df) == 192 * 4 * 2 * 3 * 2 * 2 * 2
    assert len(df[KEY[:4]].drop_duplicates()) == 192
    assert not df.duplicated(KEY + ["guard", "scenario", "ledger"]).any()
    df.to_csv(args.output / "metrics.csv", index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--window", choices=("month", "year"), required=True)
    p.add_argument("--month-data", type=Path, default=Path("pilot_data/binance_ethusdt_2026_11"))
    p.add_argument("--year-data", type=Path, default=Path("pilot_data/matrix_year"))
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())


if __name__ == "__main__":
    main()
