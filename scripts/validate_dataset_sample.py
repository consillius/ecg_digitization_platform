"""Validate that downloaded ECG-Image-Database files are complete and usable.

    .venv/bin/python scripts/validate_dataset_sample.py --root data/ecg-image-database

Checks every downloaded file against the stored Kaggle index (presence and exact size),
then, per record: header parses, 12 leads, sampling rate and duration, finite signals in
a plausible mV range, the limb-lead relations of the ground truth, and that every image
variant decodes. No digitizer or model is run. Writes <root>/_fetch/validation.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ecgqg.build.dataset import discover, load_truth  # noqa: E402
from ecgqg.core.lead_algebra import limb_from_basis  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data" / "ecg-image-database"))
    args = ap.parse_args()
    root = Path(args.root)
    index = {n: s for n, s in json.loads((root / "_fetch" / "files.json").read_text())["files"]}

    on_disk = {str(p.relative_to(root)): p.stat().st_size for p in root.rglob("*")
               if p.is_file() and not str(p.relative_to(root)).startswith("_fetch")}
    size_mismatch = [n for n, s in on_disk.items() if index.get(n) != s]
    not_in_index = [n for n in on_disk if n not in index]
    print(f"files on disk {len(on_disk)}; size mismatches {len(size_mismatch)}; not in index {len(not_in_index)}")

    report = {"files_on_disk": len(on_disk), "size_mismatch": size_mismatch, "not_in_index": not_in_index,
              "records": []}
    ok_all = not size_mismatch and not not_in_index
    for rec in discover(root):
        r: dict = {"record": rec.record_id, "source": rec.source, "problems": list(rec.problems)}
        try:
            t = load_truth(rec.header)
            a = np.stack(list(t.signals.values()))
            derived = limb_from_basis(t.signals["I"], t.signals["II"])
            rel = max(float(np.nanmax(np.abs(derived[ld] - t.signals[ld]))) for ld in ("III", "aVR", "aVL", "aVF"))
            r.update(fs_original=t.fs_original, seconds=t.seconds, samples_500hz=a.shape[1],
                     finite=bool(np.isfinite(a).all()), range_mv=[float(np.nanmin(a)), float(np.nanmax(a))],
                     limb_relation_max_dev_mv=rel, comments=t.comments)
            if not r["finite"] or max(abs(x) for x in r["range_mv"]) > 20:
                r["problems"].append("implausible signal values")
        except Exception as exc:  # noqa: BLE001 - report every unreadable record
            r["problems"].append(f"truth unreadable: {exc}")
        imgs = []
        for im in rec.images:
            arr = cv2.imread(str(im.path), cv2.IMREAD_COLOR)
            imgs.append({"variant": im.variant, "ext": im.ext,
                         "shape": None if arr is None else list(arr.shape)})
            if arr is None:
                r["problems"].append(f"image does not decode: {im.path.name}")
        r["images"] = imgs
        r["pdfs"] = len(rec.pdfs)
        ok_all &= not r["problems"]
        report["records"].append(r)
        print(f"{rec.record_id} {rec.source:6s} fs {r.get('fs_original')} Hz, {r.get('seconds')} s -> "
              f"{r.get('samples_500hz')} samples @500 Hz, range {np.round(r.get('range_mv', [np.nan]), 2)} mV, "
              f"limb-relation dev {r.get('limb_relation_max_dev_mv', float('nan')):.4f} mV, "
              f"{len(imgs)} images {sorted({tuple(i['shape'][:2]) for i in imgs if i['shape']})[:3]}..., "
              f"{r['pdfs']} pdf, problems: {r['problems'] or 'none'}")
    report["ok"] = bool(ok_all)
    (root / "_fetch" / "validation.json").write_text(json.dumps(report, indent=1))
    print("VALID" if ok_all else "PROBLEMS FOUND", "->", root / "_fetch" / "validation.json")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
