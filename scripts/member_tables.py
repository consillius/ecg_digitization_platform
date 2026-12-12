"""One ensemble member's prediction tables, cut from the ensemble's stored tables (section 6.12, the
single-member comparison). No model is run: each ensemble row stores every member's u.

    python scripts/member_tables.py --pred data/rtx/data/build/predictions --model ens_v1 --member 0 \
        --out data/eval/predictions

For each <split>_<model>.parquet in --pred (calib and test), writes <split>_<model>_m<k>.parquet with
model_id <model>_m<k>, u = members[k], sigma 0, members [u], and no error map (only the ensemble's
mean map is stored, so the member's localisation is not measured). Provenance is copied unchanged.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True, help="directory holding <split>_<model>.parquet")
    ap.add_argument("--model", default="ens_v1")
    ap.add_argument("--member", type=int, default=0)
    ap.add_argument("--splits", default="calib,test")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from ecgqg.contracts import PredictionRow, load_predictions, read_provenance, save_predictions

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"{a.model}_m{a.member}"
    for split in a.splits.split(","):
        src = Path(a.pred) / f"{split}_{a.model}.parquet"
        rows = load_predictions(src)
        if any(len(r.members) <= a.member for r in rows):
            raise SystemExit(f"{src}: a row has no member {a.member}")
        cut = [PredictionRow(image_id=r.image_id, region_id=r.region_id, split=r.split, model_id=name,
                             u=r.members[a.member], sigma=0.0, error_map_pred=[], members=[r.members[a.member]])
               for r in rows]
        dst = out / f"{split}_{name}.parquet"
        save_predictions(cut, dst, read_provenance(src))
        print(f"{dst}: {len(cut)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
