"""Run and audit the 96-family E1–E8 matrix on local Binance public archives."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from cci_divergence.indicators.cci import calculate_cci
from cci_divergence.research.event_study import CCI_PERIODS, _atr
from cci_divergence.research.run_from_binance_zip import aggregate_timeframe, load_binance_1m
from cci_divergence.signals.divergences import DIVERGENCE_TYPES, detect_divergences
from cci_divergence.signals.pivots import find_confirmed_pivots

from .engine import Settings, Signal, run_backtest
from .entry_rules import decision_indices
from .exits import ExitConfig
from .run_e8 import _archive, _bars, _metrics

ENTRIES = tuple(f"E{i}" for i in range(1, 9))
KEY = ["timeframe", "entry", "divergence", "pivots", "cci_period", "execution", "exit"]
SCENARIOS = {"base": (2, 5, 2), "stress": (4, 8, 6)}


def read_bars(frame, expected, label):
    if "open_time" not in frame:
        raise ValueError(f"{label}: unexpected header")
    df = frame.set_index(pd.DatetimeIndex(pd.to_datetime(frame["open_time"], unit="ms", utc=True)))
    if not df.index.is_monotonic_increasing or not df.index.is_unique:
        raise ValueError(f"{label}: order/uniqueness")
    df = df.reindex(expected)
    if "quote_volume" in df:
        df["turnover"] = df["quote_volume"]
    cols = ["open", "high", "low", "close"]
    vals = df[cols].to_numpy(float)
    op, hi, lo, cl = vals.T
    if (
        not np.isfinite(vals).all()
        or (lo <= 0).any()
        or (lo > np.minimum(op, cl)).any()
        or (hi < np.maximum(op, cl)).any()
    ):
        raise ValueError(f"{label}: OHLC/missing minute validation failed")
    if "volume" in df and (not np.isfinite(df.volume).all() or (df.volume < 0).any()):
        raise ValueError(f"{label}: invalid volume")
    return df


def load(args):
    is_year = args.window == "year"
    start = pd.Timestamp("2025-11-01" if is_year else "2026-11-01", tz="UTC")
    end = pd.Timestamp("2026-11-01" if is_year else "2026-12-01", tz="UTC")
    warm = start - pd.Timedelta(days=14)
    all_index = pd.date_range(warm, end, freq="min", inclusive="left")
    index = all_index[all_index >= start]
    sources = []

    def arc(p):
        sources.append((p.name, p.parent.name, Path(str(p) + ".CHECKSUM").read_text().split()[0]))
        f = _archive(p)
        # Some archives retain an identical header row in archived data? Reject instead of silently dropping.
        return f

    def months(first):
        return pd.date_range(
            first.normalize().replace(day=1), end, freq="MS", inclusive="left"
        ).strftime("%Y-%m")

    def stack(kind, listings, naming):
        return pd.concat(
            [arc(args.year_data / kind / naming(m)) for m in listings], ignore_index=True
        )

    def trade_archive(m):
        return f"ETHUSDT-1m-{m}.zip"

    if is_year:
        history = read_bars(stack("klines", months(warm), trade_archive), all_index, "trade")
        mark_rows = pd.concat(
            [
                stack("markPriceKlines", months(start), trade_archive),
                arc(args.year_data / "markPriceKlines" / "ETHUSDT-1m-2026-06-29.zip"),
            ],
            ignore_index=True,
        ).sort_values("open_time")
        marks = read_bars(mark_rows, index, "mark")
        rates = stack("fundingRate", months(start), lambda m: f"ETHUSDT-fundingRate-{m}.zip")
    else:
        warm_f = read_bars(
            arc(args.year_data / "klines" / trade_archive("2026-10")),
            all_index[all_index < start],
            "warmup",
        )
        data = args.month_data
        now = load_binance_1m(data, "ETHUSDT", start, end)
        history = pd.concat([warm_f[now.columns], now])
        assert history.index.equals(all_index)
        for p in sorted(data.glob("ETHUSDT-1m-2026-11-??.zip")):
            sources.append(
                (p.name, p.parent.name, Path(str(p) + ".CHECKSUM").read_text().split()[0])
            )
        marks = read_bars(arc(data / "ETHUSDT-1m-2026-11.zip"), index, "mark")
        rates = arc(data / "ETHUSDT-fundingRate-2026-11.zip")
    times = pd.DatetimeIndex(pd.to_datetime(rates.calc_time, unit="ms", utc=True))
    rounded = times.round("min")
    if (abs(times - rounded) > pd.Timedelta(seconds=5)).any() or not rounded.is_unique:
        raise ValueError("funding invalid timestamp/duplicate")
    keep = (rounded >= start) & (rounded < end)
    r = rates.loc[keep].copy()
    r.index = rounded[keep]
    r = r.sort_index()
    if (
        not r.index.equals(pd.date_range(start, end, freq="8h", inclusive="left"))
        or not (r.funding_interval_hours == 8).all()
        or not np.isfinite(r.last_funding_rate).all()
    ):
        raise ValueError("funding history incomplete")
    funding = {
        int(i): (float(rate), None)
        for i, rate in zip(index.get_indexer(r.index), r.last_funding_rate)
    }
    info = {
        "start": start.isoformat(),
        "end": end.isoformat(),
        "warmup": warm.isoformat(),
        "minutes": len(index),
        "funding_events": len(funding),
        "sources": sources,
        "keys": KEY,
    }
    return history, index, _bars(marks), funding, info


def signal_sets(history, index, tf):
    h1 = aggregate_timeframe(history, "60min", 60)
    ema = h1.close.ewm(span=200, adjust=False, min_periods=200).mean()
    trend = pd.Series(
        np.select(
            [(h1.close > ema) & (ema > ema.shift(24)), (h1.close < ema) & (ema < ema.shift(24))],
            ["UP", "DOWN"],
            default="NEUTRAL",
        ),
        index=h1.index + pd.Timedelta(hours=1),
    )
    frame = aggregate_timeframe(history, f"{tf}min", tf)
    o, h, l, c = (frame[k].to_numpy() for k in ("open", "high", "low", "close"))
    atr = _atr(frame).to_numpy()
    p = find_confirmed_pivots(h, l)
    opposites = {
        k: tuple(zip(*[(x.confirmation_index, x.price) for x in p if x.kind == k]))
        for k in ("high", "low")
    }
    offsets = (
        (frame.index + pd.Timedelta(minutes=tf) - index[0]) // pd.Timedelta(minutes=1)
    ).to_numpy()
    asof = (
        trend.reindex(frame.index + pd.Timedelta(minutes=tf), method="ffill")
        .fillna("NEUTRAL")
        .to_numpy()
    )
    for period in CCI_PERIODS:
        cci = calculate_cci(frame.high, frame.low, frame.close, period).to_numpy()
        closes = {int(i): (float(a), float(b)) for i, a, b in zip(offsets, c, cci) if i >= 0}
        detected = detect_divergences(p, cci)
        maxima = defaultdict(int)
        for d in detected:
            k = (d.divergence_type, d.confirmation_index, d.pivot_indices[-1])
            maxima[k] = max(maxima[k], d.pivot_count)
        groups, meta, counts = defaultdict(list), {}, defaultdict(int)
        for d in detected:
            j = d.confirmation_index
            if not 0 <= offsets[j] < len(index):
                continue
            suffix = (d.divergence_type, d.pivot_count)
            counts[suffix] += 1
            opp = opposites["high" if d.side == "long" else "low"] or ((), ())
            for e, t in decision_indices(d, o, h, l, c, cci, atr, opp).items():
                i = int(offsets[t])
                if i >= len(index):
                    continue
                sk = f"{d.divergence_type}:{d.pivot_count}:{d.pivot_indices[-1]}:{i}"
                groups[e, *suffix].append(
                    Signal(
                        sk,
                        i,
                        d.side,
                        float(c[t]),
                        float(atr[t]),
                        d.price_values[-1],
                        d.cci_values[-1],
                        d.divergence_type.startswith("hidden_"),
                    )
                )
                r = asof[t]
                relation = (
                    "with"
                    if (r, d.side) in (("UP", "long"), ("DOWN", "short"))
                    else ("against" if r != "NEUTRAL" else "neutral")
                )
                meta[sk] = (
                    r,
                    relation,
                    maxima[d.divergence_type, j, d.pivot_indices[-1]],
                    t - j,
                    int(offsets[j]),
                )
        yield period, groups, meta, counts, closes


def run(args):
    history, index, marks, funding, info = load(args)
    bars = _bars(history.loc[index[0] :])
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    frozen = set()
    if args.frozen:
        picks = pd.read_csv(args.frozen)
        frozen = set(map(tuple, picks[KEY].itertuples(index=False, name=None)))
    metrics = []
    with (args.output / "trades.csv").open("w", newline="") as ts:
        writer = None
        for tf in (15, 60):
            label = "15m" if tf == 15 else "1h"
            for period, groups, meta, counts, closes in signal_sets(history, index, tf):
                for div, pivots, exe in product(
                    DIVERGENCE_TYPES, (2, 3, 4), ("market", "near_limit")
                ):
                    outs = (
                        ("atr", "pivot_atr", "hidden_cci")
                        if div.startswith("hidden_")
                        else ("atr", "pivot_atr")
                    )
                    for out, (sc, bp) in product(outs, SCENARIOS.items()):
                        s = Settings(
                            tf,
                            ExitConfig(out),
                            exe,
                            maker_bps=bp[0],
                            taker_bps=bp[1],
                            slip_bps=bp[2],
                        )
                        equivalent = {}
                        for e in ENTRIES:
                            ident = (label, e, div, pivots, period, exe, out)
                            flags = ["all", "with", "against"] if ident in frozen else ["all"]
                            if args.filters_only:
                                flags = flags[1:]
                            for trend in flags:
                                base = groups[e, div, pivots]
                                picks = (
                                    base
                                    if trend == "all"
                                    else [sig for sig in base if meta[sig.key][1] == trend]
                                )
                                r = None
                                for constraint in (True, False) if trend == "all" else (True,):
                                    ledger = "margin_constrained" if constraint else "diagnostic"
                                    if (
                                        not constraint
                                        and r is not None
                                        and r["first_margin_block"] is None
                                    ):
                                        pass  # exact same trades, fees and sizing in both ledgers
                                    elif e == "E8" and (trend, constraint) in equivalent:
                                        r = equivalent[trend, constraint]
                                    else:
                                        r = run_backtest(
                                            bars,
                                            picks,
                                            closes,
                                            s,
                                            funding=funding,
                                            constraint=constraint,
                                            mark_bars=marks,
                                            keep_equity=False,
                                        )
                                    if e == "E1":
                                        equivalent[trend, constraint] = r
                                    stats = _metrics(r, s)
                                    attrs = dict(zip(KEY, ident)) | {
                                        "scenario": sc,
                                        "ledger": ledger,
                                        "trend_filter": trend,
                                    }
                                    by_month = defaultdict(float)
                                    for t in r["trades"]:
                                        exit_month = str(index[t["exit_minute"]])[:7]
                                        by_month[exit_month] += t["net_pnl"]
                                        if (
                                            not constraint
                                            and r is not None
                                            and r["first_margin_block"] is None
                                        ):
                                            continue  # reader can reconstruct identical diagnostic trades
                                        if e == "E8" and "E1" in ENTRIES and trend == "all":
                                            continue  # identical E1 trade rows
                                        regime, relation, maxp, delay, confirmed = meta[
                                            t["signal_key"]
                                        ]
                                        keys = ("signal_minute", "entry_minute", "exit_minute")
                                        row = (
                                            attrs
                                            | t
                                            | {
                                                "regime": regime,
                                                "trend_relation": relation,
                                                "max_pivots": maxp,
                                                "trigger_delay_bars": delay,
                                                "confirmed_minute": confirmed,
                                                "exit_month": exit_month,
                                            }
                                        )
                                        row.update(
                                            {
                                                k.replace("_minute", "_utc"): index[
                                                    t[k]
                                                ].isoformat()
                                                for k in keys
                                            }
                                        )
                                        if writer is None:
                                            writer = csv.DictWriter(ts, row.keys())
                                            writer.writeheader()
                                        writer.writerow(row)
                                    block = stats["first_margin_block"]
                                    metrics.append(
                                        attrs
                                        | stats
                                        | {
                                            "divergences_detected": counts[div, pivots],
                                            "first_margin_block_utc": index[block].isoformat()
                                            if block is not None
                                            else None,
                                            "month_net": json.dumps(by_month, sort_keys=True),
                                        }
                                    )
                print(f"{args.window} {tf}m CCI={period}: {len(metrics)} rows", flush=True)
    df = pd.DataFrame(metrics)
    if not args.filters_only:
        assert len(df.query("trend_filter=='all'")) == 3840 * 4
        assert len(df[KEY[:4]].drop_duplicates()) == 192
    df.to_csv(args.output / "metrics.csv", index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--window", choices=("month", "year"), required=True)
    for k in ("month-data", "year-data", "output", "frozen"):
        p.add_argument(f"--{k}", type=Path, required=k != "frozen")
    p.add_argument("--filters-only", action="store_true")
    args = p.parse_args()
    if args.filters_only and not args.frozen:
        p.error("--filters-only needs --frozen")
    run(args)


if __name__ == "__main__":
    main()
