"""Cut a work folder for calibrating another device class on a share of the calibration pages
(ADR-044): the full build's index restricted to a fixed subset of each calibration record's pages,
with the full build's split file, so digitize-all / labels / shards / score / calibrate run on it.

    python scripts/calib_subset.py --work data/rtx/data/build --dataset data/rtx/data/ecg-image-database \
        --share 0.333 --out data/calib_mps

Every calibration record is kept; of its n pages, max(1, round(share * n)) are taken in a fixed hash
order (the same pages on every run and machine), so the scan/photo mix of each record is sampled,
not chosen. Pages that failed on another machine stay eligible: a failure is part of the device
class being calibrated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True, help="full build folder with index.parquet and splits.json")
    ap.add_argument("--dataset", required=True, help="dataset root holding the calibration pages and their truth")
    ap.add_argument("--share", type=float, default=1 / 3, help="share of each record's pages (0 < share <= 1)")
    ap.add_argument("--split", default="calib")
    ap.add_argument("--salt", default="calib-subset-v1", help="changes the fixed page order")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if not 0 < a.share <= 1:
        raise SystemExit("--share must lie in (0, 1]")
    work, out, root = Path(a.work), Path(a.out), Path(a.dataset).resolve()

    records = json.loads((work / "splits.json").read_text())["records"]
    table = pq.read_table(work / "index.parquet")
    rows = table.to_pylist()
    by_rec: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if records.get(r["record_id"]) == a.split:
            by_rec[r["record_id"]].append(r)

    def order(r: dict) -> str:
        return hashlib.sha256(f"{a.salt}:{r['image_id']}".encode()).hexdigest()

    keep: set[str] = set()
    for pages in by_rec.values():
        k = max(1, round(a.share * len(pages)))
        keep |= {r["image_id"] for r in sorted(pages, key=order)[:k]}
    missing = [r["path"] for r in rows if r["image_id"] in keep and not (root / r["path"]).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} chosen page(s) are not under {root}, e.g. {missing[:3]}")
    sub = table.filter(pa.array([r["image_id"] in keep for r in rows]))

    out.mkdir(parents=True, exist_ok=True)
    pq.write_table(sub, out / "index.parquet")             # same schema and provenance metadata as the build
    (out / "index.parquet.stamp.json").write_text(json.dumps({"inputs": {"dataset_root": str(root)}}, indent=1))
    (out / "splits.json").write_bytes((work / "splits.json").read_bytes())
    chosen = [r for r in rows if r["image_id"] in keep]
    every = [r for rs in by_rec.values() for r in rs]
    summary = {"split": a.split, "share": a.share, "salt": a.salt, "records": len(by_rec),
               "pages": len(chosen), "pages_in_split": len(every),
               "acquisition": dict(Counter(r["acquisition"] for r in chosen)),
               "acquisition_in_split": dict(Counter(r["acquisition"] for r in every)),
               "image_ids": sorted(keep)}
    (out / "calib_subset.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "image_ids"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
