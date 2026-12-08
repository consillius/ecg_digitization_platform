"""Stage 0 measurement: training regions/s of the inspector on this machine, per precision and size.

    python scripts/c1_bench.py --machine configs/machine/mps.yaml --out data/plane_c_real/bench.json

Synthetic inputs (the data path is measured separately); full training step: forward, loss,
backward, clip, AdamW step, with the machine's micro-batch. Uses the same DeviceProfile as C1.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ecgqg.learn.bench import train_step_rate
from ecgqg.learn.config import ROOT


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "configs" / "model.yaml"))
    ap.add_argument("--machine", required=True)
    ap.add_argument("--micro", type=int, nargs="+", default=[16])
    ap.add_argument("--amp", nargs="+", default=["bf16", "fp16", "fp32"])
    ap.add_argument("--sizes", nargs="+", default=["384x768", "320x640"])
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--out")
    a = ap.parse_args()
    rows = []
    for s in a.sizes:
        size = [int(v) for v in s.split("x")]
        for amp in a.amp:
            for micro in a.micro:
                r = train_step_rate(Path(a.model), Path(a.machine), size, amp, micro, steps=a.steps)
                rows.append(r)
                print(json.dumps(r), flush=True)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
