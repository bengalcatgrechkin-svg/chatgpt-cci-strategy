"""Run E8 on validated Binance USD-M minute ZIPs and verified monthly mark/funding ZIPs."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import product
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import numpy as np
import pandas as pd

from cci_divergence.indicators.cci import calculate_cci
from cci_divergence.research.event_study import CCI_PERIODS, _atr
from cci_divergence.research.run_from_binance_zip import aggregate_timeframe, load_binance_1m
from cci_divergence.signals.divergences import DIVERGENCE_TYPES, detect_divergences
from cci_divergence.signals.pivots import find_confirmed_pivots

from .engine import Bar, Settings, Signal, run_backtest
from .exits import ExitConfig


def _archive(path: Path) -> pd.DataFrame:
    raw = path.read_bytes()
    digest, name = Path(str(path) + ".CHECKSUM").read_text().split(maxsplit=1)
    if hashlib.sha256(raw).hexdigest() != digest or name.strip() != path.name:
        raise ValueError(f"invalid checksum for {path.name}")
    with ZipFile(io.BytesIO(raw)) as archive:
        csvs = [n for n in archive.namelist() if n.endswith(".csv")]
        if len(csvs) != 1 or archive.testzip() is not None:
            raise ValueError(f"invalid archive layout or CRC: {path.name}")
        return pd.read_csv(io.BytesIO(archive.read(csvs[0])))


def _funding(path, index):
    frame = _archive(path)
    times = pd.DatetimeIndex(pd.to_datetime(frame["calc_time"], unit="ms", utc=True))
    aligned = times.round("min")
    if (abs(times - aligned) > pd.Timedelta(seconds=5)).any():
        raise ValueError("unexpected funding time offset")
    if not aligned.is_unique or not aligned.is_monotonic_increasing:
        raise ValueError("funding must be sorted and unique")
    if not (frame["funding_interval_hours"] == 8).all():
        raise ValueError("this pilot requires an eight-hour funding series")
    selected = aligned[(aligned >= index[0]) & (aligned <= index[-1])]
    expected = pd.date_range(index[0].ceil("8h"), index[-1].floor("8h"), freq="8h")
    if not selected.equals(expected):
        raise ValueError("funding coverage incomplete")
    rates = frame["last_funding_rate"].to_numpy(float)
    if not np.isfinite(rates).all():
        raise ValueError("invalid funding rates")
    return {
        int(i): (float(rate), None) for i, rate in zip(index.get_indexer(aligned), rates) if i >= 0
    }


def _bars(frame):
    return [
        Bar(*map(float, row))
        for row in frame[["open", "high", "low", "close"]].itertuples(index=False, name=None)
    ]


def _marks(path, index):
    frame = _archive(path)
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame["open_time"], unit="ms", utc=True))
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError("mark prices must be sorted and unique")
    frame = frame.reindex(index)
    bars = _bars(frame)
    if any(
        not np.isfinite((b.open, b.high, b.low, b.close)).all()
        or b.low <= 0
        or b.low > min(b.open, b.close)
        or b.high < max(b.open, b.close)
        for b in bars
    ):
        raise ValueError("mark candle continuity or OHLC failed")
    return bars


def _metrics(result, settings):
    trades = result["trades"]
    values = [t["net_pnl"] for t in trades]
    wins = [x for x in values if x > 1e-10]
    losses = [x for x in values if x < -1e-10]
    a = Counter(row[2] for row in result["attempts"])
    reasons = Counter(t["reason"] for t in trades)
    streak = worst = 0
    for x in values:
        streak = streak + 1 if x < -1e-10 else 0
        worst = max(worst, streak)
    return {
        "signals": len(result["attempts"]),
        "trades": len(trades),
        "wins": len(wins),
        "losses": len(losses),
        "flat": len(values) - len(wins) - len(losses),
        "win_rate_pct": 100 * len(wins) / len(values) if values else None,
        "expectancy": mean(values) if values else None,
        "profit_factor": sum(wins) / abs(sum(losses)) if losses else None,
        "average_win": mean(wins) if wins else None,
        "average_loss": mean(losses) if losses else None,
        "longest_loss_streak": worst,
        "mean_holding_minutes": mean([t["holding_minutes"] for t in trades]) if trades else None,
        "gross_pnl": sum(t["gross_pnl"] for t in trades),
        "net_pnl": sum(values),
        "final_balance": result["balance"],
        "roi_pct": 100 * (result["balance"] / settings.start - 1),
        "drawdown_pct": result["drawdown_pct"],
        "drawdown_usdt": result["drawdown_usdt"],
        "fees": sum(t["fees"] for t in trades),
        "funding": sum(t["funding"] for t in trades),
        "slippage": sum(t["slippage"] for t in trades),
        "isolated_proxy_adjustment": sum(t["isolated_proxy_adjustment"] for t in trades),
        "liquidations_proxy": reasons["liquidation_proxy"],
        "end_closes": reasons["end_of_window"],
        "ambiguous_minute_exits": sum(t["ambiguous"] for t in trades),
        "first_margin_block": result["first_margin_block"],
        "attempt_reasons": json.dumps(a, sort_keys=True),
        "exit_reasons": json.dumps(reasons, sort_keys=True),
    }


def run(args):
    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    if start.tzinfo is None or end.tzinfo is None:
        raise ValueError("use timezone-aware window boundaries")
    start, end = start.tz_convert("UTC"), end.tz_convert("UTC")
    if start != start.floor("h") or end != end.floor("h"):
        raise ValueError("window must align with full UTC hourly bars")
    source_start = start - pd.Timedelta(hours=args.warmup_bars)
    history = load_binance_1m(args.data_dir, "ETHUSDT", source_start, end)
    m = history.loc[start:]
    if len(m) < 60 * 48 or (history[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("invalid prices or window too short for pilot")
    mm = _bars(m)
    marks = _marks(args.mark, m.index)
    funding = _funding(args.funding, m.index)
    metrics, trades, attempts = [], [], []
    for tf in (15, 60):
        bars = aggregate_timeframe(history, f"{tf}min", tf)
        tf_step = pd.Timedelta(minutes=tf)
        minute = pd.Timedelta(minutes=1)
        offsets = [int((t + tf_step - start) / minute) for t in bars.index]
        atr = _atr(bars).to_numpy()
        p = find_confirmed_pivots(bars["high"], bars["low"])
        for period in CCI_PERIODS:
            cci = calculate_cci(bars["high"], bars["low"], bars["close"], period).to_numpy()
            close_map = {
                offsets[j]: (float(c), float(v)) for j, (c, v) in enumerate(zip(bars["close"], cci))
            }
            groups = defaultdict(list)
            for d in detect_divergences(p, cci):
                j = d.confirmation_index
                i = offsets[j]
                if not 0 <= i < len(mm):
                    continue
                key = f"{tf}:{period}:{d.divergence_type}:{d.pivot_count}:{i}"
                groups[d.divergence_type, d.pivot_count].append(
                    Signal(
                        key,
                        i,
                        d.side,
                        float(bars["close"].iloc[j]),
                        float(atr[j]),
                        d.price_values[-1],
                        d.cci_values[-1],
                        d.divergence_type.startswith("hidden_"),
                    )
                )
            for kind, count, exe in product(DIVERGENCE_TYPES, (2, 3, 4), ("market", "near_limit")):
                exits = (
                    ("atr", "pivot_atr", "hidden_cci")
                    if kind.startswith("hidden_")
                    else ("atr", "pivot_atr")
                )
                for family, constraint in product(exits, (True, False)):
                    settings = Settings(
                        tf,
                        ExitConfig(family),
                        exe,
                        maker_bps=args.maker_bps,
                        taker_bps=args.taker_bps,
                        slip_bps=args.slip_bps,
                    )
                    r = run_backtest(
                        mm,
                        groups[kind, count],
                        close_map,
                        settings,
                        funding=funding,
                        constraint=constraint,
                        mark_bars=marks,
                    )
                    ledger = "margin_constrained" if constraint else "diagnostic"
                    meta = {
                        "timeframe": "15m" if tf == 15 else "1h",
                        "cci_period": period,
                        "divergence": kind,
                        "pivots": count,
                        "execution": exe,
                        "exit": family,
                        "ledger": ledger,
                    }
                    stats = _metrics(r, settings)
                    block = stats["first_margin_block"]
                    stats["first_margin_block_utc"] = (
                        m.index[block].isoformat() if block is not None else None
                    )
                    metrics.append(meta | stats)
                    for t in r["trades"]:
                        times = {
                            k.replace("_minute", "_utc"): m.index[t[k]].isoformat()
                            for k in ("signal_minute", "entry_minute", "exit_minute")
                        }
                        trades.append(meta | t | times)
                    attempts.extend(
                        meta | {"signal_key": k, "signal_utc": m.index[i].isoformat(), "status": s}
                        for k, i, s in r["attempts"]
                    )
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, rows in [("metrics", metrics), ("trades", trades), ("attempts", attempts)]:
        pd.DataFrame(rows).to_csv(args.output / f"{filename}.csv", index=False)

    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    root = Path(__file__).parent
    manifest = {
        "symbol": "ETHUSDT",
        "exchange": "Binance USD-M Futures",
        "entry": "E8",
        "start_utc": m.index[0].isoformat(),
        "end_exclusive_utc": (m.index[-1] + pd.Timedelta(minutes=1)).isoformat(),
        "minutes": len(m),
        "warmup_hours_before_window": args.warmup_bars,
        "earliest_input_utc": source_start.isoformat(),
        "funding_events": len(funding),
        "configurations": len(metrics) // 2,
        "ledger_rows": len(metrics),
        "settings_example": asdict(
            Settings(
                15,
                ExitConfig("atr"),
                "market",
                maker_bps=args.maker_bps,
                taker_bps=args.taker_bps,
                slip_bps=args.slip_bps,
            )
        ),
        "daily_zip_sha256": {
            f.name: digest(f) for f in sorted(args.data_dir.glob("ETHUSDT-1m-????-??-??.zip"))
        },
        "funding_zip_sha256": digest(args.funding),
        "mark_zip_sha256": digest(args.mark),
        "engine_sha256": digest(root / "engine.py"),
        "runner_sha256": digest(Path(__file__)),
        "notes": [
            "example fee/slippage rates, not verified account rates",
            "approximate isolation/liquidation",
            "funding milliseconds rounded to nearest minute within 5 seconds; mark open basis",
            "no tick/lot/queue calibration; last position closed at final minute close",
            "trade minute labels are not intra-minute timestamps; monthly E8 pilot only",
        ],
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"{len(m)} minutes; {len(funding)} funding events; {len(metrics) // 2} E8 configs; {len(trades)} trade rows across both ledgers"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "mark", "funding", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--start", default="2026-11-01T00:00:00Z")
    p.add_argument("--end", default="2026-12-01T00:00:00Z")
    p.add_argument("--warmup-hours", dest="warmup_bars", type=int, default=72)
    p.add_argument("--maker-bps", type=float, default=2)
    p.add_argument("--taker-bps", type=float, default=5)
    p.add_argument("--slip-bps", type=float, default=2)
    args = p.parse_args()
    if args.warmup_bars < 0:
        p.error("warmup must be nonnegative")
    run(args)


if __name__ == "__main__":
    main()
