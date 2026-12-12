# CCI Divergence Research

Воспроизводимое исследование дивергенций цены и Commodity Channel Index. Основной исполняемый сценарий — исторический **E8** на Binance USD-M ETHUSDT. Другие входы пока перечислены в каталоге, но не выдают сделки. Проект не отправляет ордера и не нуждается в биржевых ключах.

- [Расширенный отчёт: ноябрь 2026](docs/E8_REPORT.md) — 480 независимых конфигураций на 15m/1h, выборка по пайвотам и типам, стресс издержек, сравнение market/limit.
- [Рабочее ТЗ](docs/WORKING_TZ.txt) · [структура полного бэктеста](docs/BACKTEST_STRUCTURE.md) · [правила выходов](docs/EXIT_RULES_V1.md).
- Исторический описательный анализ хранится отдельно в [архиве артефактов](review_files/README.md). Это не торговый PnL.

## Воспроизведение (Python 3.11+)

```sh
python -m pip install -e '.[dev]'
python -m pytest -q
python scripts/fetch_e8_pilot_data.py
sh scripts/run_e8_pilot.sh --output results/e8_base
sh scripts/run_e8_pilot.sh --maker-bps 4 --taker-bps 8 --slip-bps 6 --output results/e8_stress
python -m cci_divergence.backtesting.report_e8 \
  --base results/e8_base --stress results/e8_stress --output results/e8_report
```

Данные берутся из публичного Binance Data Vision; SHA-256 всех 35 архивов закреплены в [манифесте](docs/evidence/e8-binance-ethusdt-2026-11.json). Результаты `trades.csv`, `attempts.csv`, `metrics.csv` и `manifest.json` создаются локально. Генератор отчёта добавляет сопоставленные сделки на общих сигналах, недельные CSV и сравнение издержек по всем конфигурациям.

## Полная матрица (план, не результаты)

```sh
python -m cci_divergence.backtesting.experiment_plan --suite full --output research_plan/full
```

Месячный E8 не подтверждает устойчивость стратегии и не определяет оптимальное число пайвотов. Для этого нужны чёткие правила E1–E7, критерии отбора до просмотра результатов и независимый год.
