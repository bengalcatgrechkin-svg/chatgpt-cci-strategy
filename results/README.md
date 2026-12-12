# Research results layout

Store monthly runs under results/monthly/<RUN_ID>/<SYMBOL>/<INTERVAL>/ and annual runs under results/annual/<RUN_ID>/<SYMBOL>/<INTERVAL>/.

Each run should contain summary.txt, trades.csv, signals.csv and manifest.json. Cross-asset comparisons belong under results/comparisons/.

All machine timestamps are UTC. Human-readable reports must explicitly show timezone and offset, for example 2026-11-18 14:30:00 UTC+00:00. Store the original UTC timestamp even when a local display timezone is added.

Do not commit large result files; preserve manifests and reproducibility metadata.
