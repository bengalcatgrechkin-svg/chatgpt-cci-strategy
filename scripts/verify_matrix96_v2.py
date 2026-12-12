"""Verify both saved simulations, event timestamps and E1/E8 aliases."""

import csv
import gzip
import json
import sys
from collections import Counter
from itertools import pairwise
from pathlib import Path

import pandas as pd

from cci_divergence.backtesting.run_matrix import KEY


def verify(folder):
    for window in ("month", "year"):
        path = folder / window
        a = pd.read_csv(path / "metrics.csv")
        keys = [k for k in KEY if k != "entry"] + ["guard", "scenario", "ledger"]
        assert len(a) == 36864 and len(a[KEY[:4]].drop_duplicates()) == 192
        assert not a.duplicated(KEY + ["guard", "scenario", "ledger"]).any()
        x = [
            a[a.entry == e].set_index(keys).drop(columns="entry").sort_index() for e in ["E1", "E8"]
        ]
        pd.testing.assert_frame_equal(*x)
        manifest = json.loads((path / "manifest.json").read_text())
        assert manifest["minutes"] == (43200 if window == "month" else 525600)
        assert manifest["funding_events"] == (90 if window == "month" else 1095)
        dedup = Counter()
        eligible = Counter()
        with gzip.open(path / "setup_audit.csv.gz", "rt") as f:
            for row in csv.DictReader(f):
                tf = row["timeframe"]
                mins = 15 if tf == "15m" else 60
                step = pd.Timedelta(minutes=mins)
                p = [pd.Timestamp(x) for x in row["price_pivot_opens_utc"].split(";")]
                c = [pd.Timestamp(x) for x in row["cci_pivot_opens_utc"].split(";")]
                prices = json.loads(row["price_values"])
                ccis = json.loads(row["cci_values"])
                n = int(row["pivots"])
                assert len(p) == len(c) == len(prices) == len(ccis) == n
                assert all(b > a for a, b in pairwise(p)) and all(b > a for a, b in pairwise(c))
                assert all(abs(i - j) <= 2 * step for i, j in zip(p, c))
                known = pd.Timestamp(row["known_utc"])
                assert known == p[-1] + 5 * step and known >= c[-1] + 3 * step
                if row["trigger_utc"]:
                    assert pd.Timestamp(row["trigger_utc"]) >= known
                price_up = row["divergence"] in ("regular_bearish", "hidden_bullish")
                sign = 1 if price_up else -1
                assert all(sign * (b - a) > 0 for a, b in pairwise(prices))
                assert all(sign * (b - a) < 0 for a, b in pairwise(ccis))
                key = (tf, n, row["divergence"])
                if row["entry"] == "E1":
                    dedup[key] += 1
                if row["status"] == "eligible_before_execution":
                    eligible[key] += 1
        print(
            f"{window}: 36,864 rows; E1/E8 equal; price/CCI ordering, delay and directions verified for {sum(dedup.values())} setups across 4 CCI periods; {sum(eligible.values())} eligible triggers",
            flush=True,
        )
        assert {(tf, n) for tf, n, d in dedup if dedup[tf, n, d] > 0}.issubset(
            {(tf, n) for tf in ["15m", "1h"] for n in [2, 3, 4]}
        )
        for tf in ["15m", "1h"]:
            print(
                tf,
                ", ".join(
                    f"{n}: {sum(dedup[tf, n, d] for t, j, d in dedup if (t, j) == (tf, n))}"
                    for n in [2, 3, 4]
                ),
            )


if __name__ == "__main__":
    verify(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/e8_matrix_v2"))
