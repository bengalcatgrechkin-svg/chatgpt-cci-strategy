"""Download the content-pinned public minute and funding archives used by Matrix 96."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from json import loads
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "pilot_data/matrix_year"
ORIGIN = "https://data.binance.vision/data/futures/um"


def fetch(item):
    name, category, digest = item
    target = DEST / category / name
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists() or sha256(target.read_bytes()).hexdigest() != digest:
        daily = name == "ETHUSDT-1m-2026-06-29.zip"
        scope = "daily" if daily else "monthly"
        segment = "" if category == "fundingRate" else "1m/"
        with urlopen(f"{ORIGIN}/{scope}/{category}/ETHUSDT/{segment}{name}", timeout=35) as r:
            content = r.read(8_000_001)
        if len(content) > 8_000_000 or sha256(content).hexdigest() != digest:
            raise ValueError(f"archive does not match pinned hash: {category}/{name}")
        with NamedTemporaryFile(dir=target.parent, delete=False) as f:
            f.write(content)
        Path(f.name).replace(target)
    Path(str(target) + ".CHECKSUM").write_text(f"{digest}  {name}\n", encoding="ascii")


def main():
    manifest = loads((ROOT / "docs/evidence/matrix-year.json").read_text())
    with ThreadPoolExecutor(max_workers=6) as executor:
        list(executor.map(fetch, manifest["sources"]))
    print(f"Verified {len(manifest['sources'])} archives in {DEST.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
