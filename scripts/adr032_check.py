"""ADR-032 check on real pages: the plane-B cache (adapter 1.0) against a cache of the same images
made with adapter 1.1 (upside-down pages digitized again turned 180 degrees).

    python scripts/adr032_check.py --work data/plane_b_real --old cache --new cache_v11 \
        --old-labels labels.parquet --new-labels labels_v11.parquet

Reports: pages whose outcome changed; that every page not turned is bit-identical to before;
and, for turned pages, the label error against the ground truth before and after.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from ecgqg.contracts import load_digitizer_result, load_index, load_labels


def _ledger(cache: Path) -> dict[str, dict]:
    out = {}
    for ln in (cache / "ledger.jsonl").read_text().splitlines():
        r = json.loads(ln)
        if r["kind"] == "image":
            out[r["image_id"]] = r
    return out


def _same(a: Path, b: Path) -> bool:
    A, B = load_digitizer_result(a), load_digitizer_result(b)
    return A.jpeg_bytes() == B.jpeg_bytes() and A.regions == B.regions and all(
        np.array_equal(A.signals[k], B.signals[k], equal_nan=True) for k in A.signals)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="data/plane_b_real")
    ap.add_argument("--old", default="cache")
    ap.add_argument("--new", default="cache_v11")
    ap.add_argument("--old-labels", default="labels.parquet")
    ap.add_argument("--new-labels", default="labels_v11.parquet")
    a = ap.parse_args()
    w = Path(a.work)
    idx = {r.image_id: r for r in load_index(w / "index.parquet")}
    old, new = _ledger(w / a.old), _ledger(w / a.new)
    turned = {i for i, r in new.items() if r.get("orientation_deg") == 180}
    passes = Counter(r.get("passes") for r in new.values())

    changed, identical, differ = [], 0, []
    for iid in sorted(idx):
        o, n = old.get(iid), new.get(iid)
        if o is None or n is None:
            continue
        if (o["status"], o.get("reason")) != (n["status"], n.get("reason")) or iid in turned:
            changed.append({"image": Path(idx[iid].path).stem, "variant": f"{idx[iid].group}/{idx[iid].variant}",
                            "old": o.get("reason") or o["status"], "new": n.get("reason") or n["status"],
                            "turned_180": iid in turned})
        if iid not in turned and o["status"] == n["status"] == "done":
            if _same(w / a.old / iid, w / a.new / iid):
                identical += 1
            else:
                differ.append(Path(idx[iid].path).stem)

    def per_image(path: Path) -> dict[str, float]:
        rows = [r for r in load_labels(path) if r.label_status == "ok"]
        by: dict[str, list[float]] = {}
        for r in rows:
            by.setdefault(r.image_id, []).append(r.error_mv)
        return {k: float(np.median(v)) for k, v in by.items()}

    lo, ln = per_image(w / a.old_labels), per_image(w / a.new_labels)
    rows = []
    for iid in sorted(turned):
        rows.append({"image": Path(idx[iid].path).stem, "old_median_mv": lo.get(iid), "new_median_mv": ln.get(iid),
                     "old": old.get(iid, {}).get("reason") or old.get(iid, {}).get("status")})
    allo = [r.error_mv for r in load_labels(w / a.old_labels) if r.label_status == "ok"]
    alln = [r.error_mv for r in load_labels(w / a.new_labels) if r.label_status == "ok"]
    report = {
        "images": len(new), "turned_180": len(turned), "passes": dict(passes),
        "not_turned_done_in_both": identical + len(differ), "bit_identical": identical, "differ": differ,
        "changed": changed, "turned_pages": rows,
        "labelled_regions": {"old": len(allo), "new": len(alln)},
        "share_above_0.1mV": {"old": float(np.mean(np.array(allo) > 0.1)), "new": float(np.mean(np.array(alln) > 0.1))},
        "median_mv": {"old": float(np.median(allo)), "new": float(np.median(alln))},
    }
    print(json.dumps(report, indent=1))
    (w / "adr032_report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
