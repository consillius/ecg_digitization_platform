"""One trained inspector's score for every sample of one shard split, for analysis before the C2
scorer exists (GPU stage 5: the go/no-go needs per-region predictions, not only the trainer's
summary metrics).

    python scripts/predict_split.py --model runs/ens_v1/seed0/model.pt --shards data/build/shards \
        --split val --out runs/ens_v1/seed0/pred_val.parquet

Writes image_id, region_id, record_id, u (predicted log-error) and log_error (the label).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader

from ecgqg.learn.config import ModelConfig
from ecgqg.learn.data import EvalDataset, ShardSplit
from ecgqg.learn.model import Inspector


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--shards", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    ck = torch.load(a.model, map_location="cpu", weights_only=True)
    cfg = ModelConfig.model_validate(ck["config"])
    model = Inspector(cfg, pretrained=False)
    model.load_state_dict(ck["model"])
    model.to(dev).eval()
    split = ShardSplit(a.shards, a.split, False)
    loader = DataLoader(EvalDataset(split, cfg.input), batch_size=a.batch, shuffle=False, num_workers=a.workers)
    t0, us = time.monotonic(), []
    with torch.no_grad():
        for x, _, _ in loader:
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                s, _ = model(x.to(dev))
            us.append(s.float().cpu().numpy().reshape(-1))
    u = np.concatenate(us)
    assert len(u) == split.n
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"image_id": split.image_id, "region_id": split.region_id, "record_id": split.record_id,
                             "u": u.astype(np.float64), "log_error": split.log_error.astype(np.float64)}), a.out)
    print(f"{split.n} {a.split} samples in {time.monotonic() - t0:.0f} s -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
