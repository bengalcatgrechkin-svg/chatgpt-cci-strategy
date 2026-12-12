"""Fetch public, checksum-verified archives for the predeclared V3 windows."""

import concurrent.futures
import hashlib
import io
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path("pilot_data/matrix_v3")
BASE = "https://data.binance.vision/data/futures/um/"


def sources():
    sym = "ETHUSDT"
    for month in [f"2025-{i:02d}" for i in range(4, 10)]:
        for kind in ["klines", "markPriceKlines", "fundingRate"]:
            if month == "2025-04" and kind != "klines":
                continue
            tail = (
                f"{sym}/{sym}-fundingRate-{month}.zip"
                if kind == "fundingRate"
                else f"{sym}/1m/{sym}-1m-{month}.zip"
            )
            yield f"monthly/{kind}/{tail}", ROOT / "earlier" / kind / Path(tail).name
    for day in range(1, 11):
        for kind in ["klines", "markPriceKlines"]:
            name = f"{sym}-1m-2026-12-{day:02d}.zip"
            yield f"daily/{kind}/{sym}/1m/{name}", ROOT / "december" / kind / name


def fetch(item):
    remote, f = item
    c = f.with_suffix(".zip.CHECKSUM")
    for i in range(3):
        try:
            if f.exists() and c.exists():
                blob, note = f.read_bytes(), c.read_bytes()
            else:
                with urllib.request.urlopen(BASE + remote + ".CHECKSUM", timeout=10) as r:
                    note = r.read()
                with urllib.request.urlopen(BASE + remote, timeout=20) as r:
                    blob = r.read()
            assert hashlib.sha256(blob).hexdigest() == note.split()[0].decode()
            with zipfile.ZipFile(io.BytesIO(blob)) as z:
                assert len(z.namelist()) == 1 and z.testzip() is None
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(blob)
            c.write_bytes(note)
            print("verified", remote, flush=True)
            return
        except (OSError, TimeoutError, AssertionError, zipfile.BadZipFile):
            if i == 2:
                raise
            time.sleep(i + 1)


if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(fetch, sources()))
