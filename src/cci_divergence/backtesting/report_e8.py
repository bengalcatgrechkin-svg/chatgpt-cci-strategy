"""Summarize the base/stress E8 replay without pooling independent bankrolls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["timeframe", "cci_period", "divergence", "pivots", "execution", "exit", "ledger"]
METRICS = [
    "trades",
    "net_pnl",
    "final_balance",
    "roi_pct",
    "drawdown_pct",
    "win_rate_pct",
    "expectancy",
    "profit_factor",
    "first_margin_block",
]


def _table(columns, rows):
    def fmt(x):
        if pd.isna(x):
            return "—"
        return f"{x:.2f}" if isinstance(x, (float, np.floating)) else str(x)

    return "\n".join(
        [
            "| " + " | ".join(columns) + " |",
            "| " + " | ".join(["---"] * len(columns)) + " |",
            *["| " + " | ".join(map(fmt, row)) + " |" for row in rows],
        ]
    )


def _verify_same_experiment(base, stress):
    b = json.loads((base / "manifest.json").read_text())
    s = json.loads((stress / "manifest.json").read_text())
    fields = (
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
        "configurations",
    )
    if any(b[k] != s[k] for k in fields):
        raise ValueError("base and stress must use identical data and simulator")
    omit = {"maker_bps", "taker_bps", "slip_bps"}
    if {k: v for k, v in b["settings_example"].items() if k not in omit} != {
        k: v for k, v in s["settings_example"].items() if k not in omit
    }:
        raise ValueError("non-cost settings differ between base and stress")
    return b, s


def generate(base: Path, stress: Path, output: Path, min_trades: int):
    manifest, stressed = _verify_same_experiment(base, stress)
    baseline = pd.read_csv(base / "metrics.csv")
    stressline = pd.read_csv(stress / "metrics.csv")
    m = baseline.merge(
        stressline[KEY + METRICS],
        on=KEY,
        how="outer",
        suffixes=("_base", "_stress"),
        validate="one_to_one",
        indicator=True,
    )
    if (m._merge != "both").any() or len(m) != manifest["configurations"] * 2:
        raise ValueError("configuration coverage differs from manifest")
    m = m.drop(columns="_merge")
    m["stress_delta"] = m.net_pnl_stress - m.net_pnl_base
    m["active_base"] = m.trades_base > 0
    active = m[m.ledger == "margin_constrained"].copy()
    own = pd.read_csv(base / "trades.csv").query("ledger == 'margin_constrained'")
    own["entry_week_utc"] = pd.to_datetime(own.entry_utc, utc=True).dt.strftime("%G-W%V")
    weekly = own.groupby(KEY + ["entry_week_utc"], as_index=False).agg(
        trades=("net_pnl", "count"),
        net_pnl=("net_pnl", "sum"),
        fees=("fees", "sum"),
        funding=("funding", "sum"),
        slippage=("slippage", "sum"),
    )
    paired_keys = [k for k in KEY if k not in ("execution", "ledger")] + ["signal_key"]
    paired = own[own.execution == "market"].merge(
        own[own.execution == "near_limit"],
        on=paired_keys,
        suffixes=("_market", "_limit"),
        validate="one_to_one",
    )
    paired["delta_limit_minus_market"] = paired.net_pnl_limit - paired.net_pnl_market
    output.mkdir(parents=True, exist_ok=True)
    m.to_csv(output / "comparison.csv", index=False)
    weekly.to_csv(output / "weekly_by_configuration.csv", index=False)
    paired[paired_keys + ["net_pnl_market", "net_pnl_limit", "delta_limit_minus_market"]].to_csv(
        output / "matched_entries.csv", index=False
    )
    summary = [
        "# Отчёт E8: исторический пилот ETHUSDT",
        "",
        f"**{manifest['exchange']} · {manifest['start_utc']} → {manifest['end_exclusive_utc']} (не включая конец)**",
        (
            f"Проверено {manifest['minutes']:,} минут и {manifest['funding_events']} ставок funding. "
            f"{manifest['configurations']} конфигураций; у каждой отдельный счёт. "
            "Таблицы ниже — по счёту с ограниченной маржой; CSV включает и диагностический."
        ),
        "",
        (
            "Старт 200 USDT; изолированная маржа 50 USDT ×10, без реинвестирования. "
            "Market — на следующем доступном минутном открытии; near-limit — 0,15 ATR, TTL 2 свечи. "
            "Внутриминутное исполнение, mark и ликвидация моделируются приближённо."
        ),
        "",
        "## Издержки, б.п.",
        "",
        _table(
            ["Сценарий", "Maker", "Taker", "Рын. проскальзывание"],
            [
                (name, *(f["settings_example"][k] for k in ("maker_bps", "taker_bps", "slip_bps")))
                for name, f in [("База", manifest), ("Стресс", stressed)]
            ],
        ),
        "",
        "## Выборка по таймфреймам и пайвотам",
        "",
        "«Плюс» означает net > 0 после издержек. Нулевые конфигурации входят в знаменатель.",
        "",
    ]
    rows = []
    for (tf, p), g in active.groupby(["timeframe", "pivots"], sort=False):
        rows.append(
            (
                tf,
                p,
                len(g),
                int(g.active_base.sum()),
                g.trades_base.median(),
                int((g.net_pnl_base > 0).sum()),
                int((g.net_pnl_stress > 0).sum()),
                int(((g.net_pnl_base > 0) & (g.net_pnl_stress <= 0)).sum()),
            )
        )
    summary += [
        _table(
            [
                "ТФ",
                "Pivot",
                "Клеток",
                "Со сделками",
                "Медиана сделок",
                "Плюс база",
                "Плюс стресс",
                "Плюс → не плюс",
            ],
            rows,
        ),
        "",
        "## Подборка по net PnL (по 5 на ТФ)",
        "",
        (
            f"Только от {min_trades} сделок в базе. Порог описательный; подбор по этому же месяцу "
            "создаёт смещение отбора. Стресс не заменяет независимый год."
        ),
        "",
    ]
    lead = [
        "divergence",
        "pivots",
        "cci_period",
        "execution",
        "exit",
        "trades_base",
        "net_pnl_base",
        "net_pnl_stress",
        "final_balance_base",
        "drawdown_pct_base",
        "win_rate_pct_base",
    ]
    for tf, g in active.groupby("timeframe", sort=False):
        ranked = (
            g[g.trades_base >= min_trades]
            .sort_values(["net_pnl_base", *KEY], ascending=[False] + [True] * len(KEY))
            .head(5)
        )
        summary += [
            f"### {tf}",
            "",
            _table(
                [
                    "Тип",
                    "Pivot",
                    "CCI",
                    "Вход",
                    "Выход",
                    "Сделок",
                    "Net база",
                    "Net стресс",
                    "Баланс",
                    "DD %",
                    "Win %",
                ],
                ranked[lead].itertuples(index=False, name=None),
            ),
            "",
        ]
    mix = []
    for (tf, div), g in active.groupby(["timeframe", "divergence"], sort=False):
        mix.append(
            (
                tf,
                div,
                len(g),
                int(g.active_base.sum()),
                int((g.net_pnl_base > 0).sum()),
                int((g.net_pnl_stress > 0).sum()),
                g.loc[g.active_base, "expectancy_base"].median(),
            )
        )
    summary += [
        "## Разрез по типам",
        "",
        _table(
            [
                "ТФ",
                "Тип",
                "Клеток",
                "Со сделками",
                "Плюс база",
                "Плюс стресс",
                "Медиана expectancy (активные)",
            ],
            mix,
        ),
        "",
        "## Market и near-limit",
        "",
        (
            "Сопоставлены только исполнения одного и того же сигнала в одной конфигурации выхода. "
            "Пропущенные лимитки здесь не участвуют, поэтому это дополнение, а не замена сравнению стратегий."
        ),
        "",
    ]
    rows = [
        (
            tf,
            len(g),
            g.delta_limit_minus_market.median(),
            int((g.delta_limit_minus_market > 0).sum()),
        )
        for tf, g in paired.groupby("timeframe", sort=False)
    ]
    summary += [
        _table(["ТФ", "Пар", "Медиана net (limit − market)", "Пар в пользу limit"], rows),
        "",
        "## Выходы и качество исполнения",
        "",
        "Числа — записи симуляции, не уникальные рыночные события: сигналы переиспользуются разными конфигурациями.",
        "",
        _table(
            ["ТФ", "Причина", "Записей", "Медиана net", "Медиана минут", "Неоднозначных"],
            [
                (
                    tf,
                    reason,
                    len(g),
                    g.net_pnl.median(),
                    g.holding_minutes.median(),
                    int(g.ambiguous.sum()),
                )
                for (tf, reason), g in own.groupby(["timeframe", "reason"], sort=False)
            ],
        ),
        "",
        "## Как читать выводы",
        "",
        (
            "- Группы 2/3/4 перекрываются; сравнение частоты не доказывает превосходства входа. "
            "Редкие 3/4-pivot требуют независимой истории."
        ),
        (
            "- Недельный CSV группирует по неделе входа (ISO UTC), а не начисляет PnL в момент закрытия. "
            "Его нельзя складывать поперёк конфигураций как доход портфеля."
        ),
        (
            "- Этот отчёт относится только к E8; не тестирует E1–E7, Bybit, сигнальщик или демо. "
            "До вывода об устойчивости нужны непересекающийся год, проверка очереди/тиков/лотности "
            "и правила отбора до просмотра года."
        ),
        "",
        (
            "`comparison.csv`: все конфигурации и оба счёта, `matched_entries.csv`: общие исполнения, "
            "`weekly_by_configuration.csv`: недельные срезы. Детали исполнения — в базовых и стрессовых trades/attempts."
        ),
        "",
    ]
    (output / "report.md").write_text("\n".join(summary), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("base", "stress", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--min-trades", type=int, default=10)
    a = parser.parse_args()
    if a.min_trades < 1:
        parser.error("--min-trades must be positive")
    generate(a.base, a.stress, a.output, a.min_trades)
    print(a.output / "report.md")


if __name__ == "__main__":
    main()
