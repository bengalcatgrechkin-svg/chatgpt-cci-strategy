# CCI Divergence Research

Воспроизводимый исторический бэктест **96 семейств CCI-дивергенций**, 15m/1h, Binance USD-M ETHUSDT. В каждом окне — 3 840 конфигураций до сценариев издержек и двух режимов учёта. Программа не выставляет ордера и не нуждается в биржевых ключах.

- [Полный отчёт](docs/MATRIX_REPORT.md) · [матрица 96×2 ТФ](docs/results/all_96_by_timeframe.csv) · [протокол сравнения](docs/MATRIX_PROTOCOL.md).
- [Рабочее ТЗ](docs/WORKING_TZ.txt) · [правила выходов](docs/EXIT_RULES_V1.md) · [отдельный отчёт пилота E8](docs/E8_REPORT.md).
- Исторический описательный анализ хранится в [архиве артефактов](review_files/README.md). Это не торговый PnL.

## Полная матрица

```sh
python -m pip install -e '.[dev]'
python -m pytest -q
python scripts/fetch_e8_pilot_data.py
python scripts/fetch_matrix_data.py
sh scripts/run_matrix96.sh
```

Результаты записываются в `results/e8_matrix96/`: `month/`, `year/`, `filters/`, `report/`. Исторический год предшествует ноябрю; это непересекающаяся проверка переносимости, а не форвард. Устойчивого лидера, выбранного по ноябрю, не найдено.

## Отдельное воспроизведение пилота E8 (Python 3.11+)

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

## V2: независимые экстремумы, шок и волатильность

- [Правила V2](docs/V2_PROTOCOL.md) · [Отчёт](docs/V2_REPORT.md) · [96×2: таблица](docs/results/all_96_v2_by_timeframe.csv).
- Воспроизведение на тех же закреплённых архивах: `sh scripts/run_matrix96_v2.sh`. Проверка результатов: `python scripts/verify_matrix96_v2.py`.
- V1 по-прежнему доступен отдельно. V2 — историческое исследование, не подтверждённая система исполнения.

## V3: подтверждение ценой и разбор комиссий

[Результаты V3](docs/V3_REPORT.md) · [Протокол](docs/V3_PROTOCOL.md) · [CSV сравнения](docs/results/v3_frozen_comparison.csv).
`sh scripts/run_matrix96_v3.sh` воспроизводит сравнение на четырёх окнах. Продакшн и реальные ордера не входят в проект.
