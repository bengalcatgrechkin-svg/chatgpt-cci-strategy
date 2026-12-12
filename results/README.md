# Research result layout

Monthly experiments: results/monthly/<RUN_ID>/<SYMBOL>/<INTERVAL>/
Annual experiments: results/annual/<RUN_ID>/<SYMBOL>/<INTERVAL>/
Cross-run comparisons: results/comparisons/

Each completed run should write summary.txt, trades.csv, signals.csv and manifest.json. Reports must show each entry and exit timestamp, LONG/SHORT direction, timezone name and UTC offset. UTC remains the canonical stored timezone.

Large generated outputs are not committed; small manifests and report templates are.