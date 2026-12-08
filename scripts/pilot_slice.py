"""Cut the GPU stage 2 pilot work folder out of a full build: the index restricted to the pilot
images, with the full build's split file, so `make digitize-all / labels / shards WORK=<out>` run
on the pilot alone.

    python scripts/pilot_slice.py --work data/build --out data/pilot

The pilot is the 182 images the Mac digitized with adapter 1.1 (configs/pilot/mac182.txt), for
the comparison with the Mac, plus --extra images of other records, half scans and half photos,
chosen by a fixed hash order (so the same images on every run).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default="data/build", help="full build folder with index.parquet and splits.json")
    ap.add_argument("--out", default="data/pilot")
    ap.add_argument("--ids", default=str(ROOT / "configs" / "pilot" / "mac182.txt"))
    ap.add_argument("--extra", type=int, default=18, help="images of other records added (half scan, half photo)")
    a = ap.parse_args()
    work, out = Path(a.work), Path(a.out)

    mac = {ln.strip() for ln in Path(a.ids).read_text().splitlines() if ln.strip() and not ln.startswith("#")}
    table = pq.read_table(work / "index.parquet")
    rows = table.to_pylist()
    have = {r["image_id"] for r in rows}
    missing = sorted(mac - have)
    if missing:
        raise SystemExit(f"{len(missing)} of the {len(mac)} Mac images are not in {work}/index.parquet, "
                         f"e.g. {missing[:3]}")
    mac_records = {r["record_id"] for r in rows if r["image_id"] in mac}

    def order(r: dict) -> str:
        return hashlib.sha256(f"pilot:{r['image_id']}".encode()).hexdigest()

    extra: list[dict] = []
    for acq in ("scan", "photo"):
        pool = sorted((r for r in rows if r["record_id"] not in mac_records and r["acquisition"] == acq
                       and r["group"] in ("D0", "D1")), key=order)
        extra += pool[: a.extra // 2 + (a.extra % 2 if acq == "scan" else 0)]
    keep = mac | {r["image_id"] for r in extra}
    pilot = table.filter(pa.array([r["image_id"] in keep for r in rows]))

    out.mkdir(parents=True, exist_ok=True)
    pq.write_table(pilot, out / "index.parquet")          # same schema and metadata (provenance) as the build
    stamp = work / "index.parquet.stamp.json"
    if stamp.exists():
        shutil.copy2(stamp, out / "index.parquet.stamp.json")    # dataset root
    shutil.copy2(work / "splits.json", out / "splits.json")
    summary = {"images": pilot.num_rows, "mac_images": len(mac), "extra_images": len(extra),
               "extra": [{k: r[k] for k in ("image_id", "record_id", "group", "acquisition", "variant")}
                         for r in extra]}
    (out / "pilot_slice.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "extra"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
