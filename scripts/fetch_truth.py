"""Fetch the ground truth of one split from Kaggle and cut a work folder that relabels it from an
existing digitizer cache (no page images needed).

    python scripts/fetch_truth.py --work data/rtx/data/build --split test \
        --dataset data/rtx/data/ecg-image-database --out data/eval_test

Downloads <record>.hea and <record>.dat of every record of the split into --dataset (files already
there with the listed size are skipped), using the Kaggle file list stored by `ecgqg fetch-dataset
list` (--file-list). Then writes --out/index.parquet (the build's index restricted to the split,
same schema and provenance), its stamp naming --dataset as the dataset root, and splits.json, so

    ecgqg labels --cache <work>/cache --index <out>/index.parquet --splits <out>/splits.json \
        --out <out>/labels.parquet

rebuilds the split's labels and label_diagnostics.parquet on this machine.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True, help="build folder with index.parquet and splits.json")
    ap.add_argument("--split", default="test")
    ap.add_argument("--dataset", required=True, help="dataset root to download the truth into")
    ap.add_argument("--file-list", default="data/ecg-image-database/_fetch/files.json",
                    help="Kaggle file list stored by `ecgqg fetch-dataset list`")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from ecgqg.build import fetch as F

    work, root, out = Path(a.work), Path(a.dataset).resolve(), Path(a.out)
    records = json.loads((work / "splits.json").read_text())["records"]
    chosen = {r for r, s in records.items() if s == a.split}
    files = [tuple(f) for f in json.loads(Path(a.file_list).read_text())["files"]]
    plan = []
    for name, size in files:
        parts = name.split("/")
        if len(parts) == 3 and parts[1] in chosen and parts[2] in (f"{parts[1]}.hea", f"{parts[1]}.dat"):
            plan.append((name, size))
    found = {n.split("/")[1] for n, _ in plan}
    if found != chosen:
        raise SystemExit(f"{len(chosen - found)} record(s) of {a.split} are not in the file list, "
                         f"e.g. {sorted(chosen - found)[:3]}")
    todo = [(n, s) for n, s in plan if not ((root / n).exists() and (root / n).stat().st_size == s)]
    print(f"{a.split}: {len(chosen)} records, {len(plan)} truth files "
          f"({sum(s for _, s in plan) / 1e6:.1f} MB), {len(todo)} to download", flush=True)
    if todo:
        (root / "_fetch").mkdir(parents=True, exist_ok=True)
        res = F.fetch_files(F.KaggleClient.from_env(), root, todo)
        bad = [r for r in res if r["status"] not in ("downloaded", "exists", "unzipped")]
        if bad:
            raise SystemExit(f"{len(bad)} download(s) failed, e.g. {bad[:2]}")
    still = [n for n, s in plan if not ((root / n).exists() and (root / n).stat().st_size == s)]
    if still:
        raise SystemExit(f"{len(still)} truth file(s) missing or of the wrong size, e.g. {still[:3]}")

    table = pq.read_table(work / "index.parquet")
    keep = [records.get(r) == a.split for r in table.column("record_id").to_pylist()]
    sub = table.filter(pa.array(keep))
    out.mkdir(parents=True, exist_ok=True)
    pq.write_table(sub, out / "index.parquet")            # same schema and provenance metadata as the build
    (out / "index.parquet.stamp.json").write_text(json.dumps({"inputs": {"dataset_root": str(root)}}, indent=1))
    (out / "splits.json").write_bytes((work / "splits.json").read_bytes())
    print(f"{out / 'index.parquet'}: {sub.num_rows} {a.split} pages; truth under {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
