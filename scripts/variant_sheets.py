"""Contact sheets for checking configs/variants.yaml: one sheet per dataset group, one row per
record, one column per variant suffix. Written to <out>/variants_<group>.jpg."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2
import numpy as np

TW, TH = 200, 155


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/ecg-image-database")
    ap.add_argument("--out", default="data/plane_b_check/variants")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for gdir in sorted(Path(a.dataset).glob("D[0-9]")):
        recs = sorted(p for p in gdir.iterdir() if p.is_dir())
        files = {r.name: {re.split(r"[_.]", f.name)[2]: f for f in r.iterdir()
                          if f.suffix.lower() in (".png", ".jpg", ".jpeg")} for r in recs}
        variants = sorted({v for d in files.values() for v in d})
        sheet = np.full((24 + TH * len(recs), 90 + TW * len(variants), 3), 255, np.uint8)
        for j, v in enumerate(variants):
            cv2.putText(sheet, v, (90 + j * TW + 80, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 200), 2)
        for i, r in enumerate(recs):
            cv2.putText(sheet, r.name[-6:], (4, 24 + i * TH + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200), 1)
            for j, v in enumerate(variants):
                f = files[r.name].get(v)
                if f is None:
                    continue
                im = cv2.imread(str(f), cv2.IMREAD_REDUCED_COLOR_4)
                s = min((TW - 6) / im.shape[1], (TH - 6) / im.shape[0])
                t = cv2.resize(im, (int(im.shape[1] * s), int(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
                y, x = 24 + i * TH + 3, 90 + j * TW + 3
                sheet[y:y + t.shape[0], x:x + t.shape[1]] = t
        cv2.imwrite(str(out / f"variants_{gdir.name}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])
        print(out / f"variants_{gdir.name}.jpg", len(recs), "records", variants)


if __name__ == "__main__":
    main()
