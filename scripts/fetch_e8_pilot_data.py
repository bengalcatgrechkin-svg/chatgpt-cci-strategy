"""Fetch the public, content-pinned data for the November E8 pilot (no key)."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
ORIGIN = "https://data.binance.vision/data/futures/um"
DEST = ROOT / "pilot_data/binance_ethusdt_2026_11"


def fetch(job):
    route, name, digest = job
    path = DEST / name
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        with urlopen(f"{ORIGIN}/{route}/{name}", timeout=30) as response:
            data = response.read(8_000_001)
        if len(data) > 8_000_000 or hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"archive hash mismatch: {name}")
        temp = path.with_suffix(".partial")
        temp.write_bytes(data)
        os.replace(temp, path)
    Path(str(path) + ".CHECKSUM").write_text(f"{digest}  {name}\n", encoding="ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    manifest = json.loads((ROOT / "docs/evidence/e8-binance-ethusdt-2026-11.json").read_text())
    jobs = [
        ("daily/klines/ETHUSDT/1m", name, digest)
        for name, digest in manifest["daily_zip_sha256"].items()
    ]
    jobs += [
        (
            "monthly/markPriceKlines/ETHUSDT/1m",
            "ETHUSDT-1m-2026-11.zip",
            manifest["mark_zip_sha256"],
        ),
        (
            "monthly/fundingRate/ETHUSDT",
            "ETHUSDT-fundingRate-2026-11.zip",
            manifest["funding_zip_sha256"],
        ),
    ]
    DEST.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(fetch, jobs))
    print(f"{len(jobs)} verified archives in {DEST.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
