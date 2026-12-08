"""Stage 0 measurement: training regions/s of the inspector on this machine, per precision and size.

    python scripts/c1_bench.py --machine configs/machine/mps.yaml --out data/plane_c_real/bench.json

Synthetic inputs (the data path is measured separately); full training step: forward, loss,
backward, clip, AdamW step, with the machine's micro-batch. Uses the same DeviceProfile as C1.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import torch

from ecgqg.learn.config import ROOT, TrainConfig, _merge, _read_yaml
from ecgqg.learn.device import DeviceProfile
from ecgqg.learn.model import Inspector, inspector_loss, param_groups


def bench(model_cfg: Path, machine_cfg: Path, size: list[int], amp: str, micro: int, steps: int) -> dict:
    m = _merge(_read_yaml(model_cfg), {"input": {"size": size}})
    mc = _merge(_read_yaml(machine_cfg), {"amp_dtype": amp, "micro_batch": micro})
    cfg = TrainConfig.model_validate({"model": m, "machine": mc})
    prof = DeviceProfile.from_config(cfg.machine)
    model = Inspector(cfg.model, pretrained=False).to(prof.device, memory_format=prof.memory_format).train()
    o = cfg.model.optim
    opt = torch.optim.AdamW(param_groups(model, o.lr_backbone, o.lr_heads, o.weight_decay, False))
    scaler = prof.grad_scaler()
    x = torch.randint(0, 256, (micro, len(cfg.model.input.channels), *size), dtype=torch.uint8)
    x = prof.to_device(x).contiguous(memory_format=prof.memory_format)
    y, ym = prof.to_device(torch.randn(micro)), prof.to_device(torch.randn(micro, 24))

    def step() -> float:
        with prof.autocast():
            s, mp = model(x)
        loss, _, _ = inspector_loss(s, mp, y, ym, cfg.model.loss)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        return float(loss.detach())

    for _ in range(3):
        step()
    prof.synchronize()
    t = time.perf_counter()
    losses = [step() for _ in range(steps)]
    prof.synchronize()
    dt = time.perf_counter() - t
    out = {"size": size, "amp": amp, "micro_batch": micro, "regions_per_s": micro * steps / dt,
           "finite": all(torch.isfinite(torch.tensor(losses)).tolist()), "mem_gb": prof.peak_memory_gb()}
    return out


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
                r = bench(Path(a.model), Path(a.machine), size, amp, micro, a.steps)
                rows.append(r)
                gc.collect()                       # free this configuration's model before the next
                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()
                elif torch.cuda.is_available():
                    torch.cuda.empty_cache()
                print(json.dumps(r), flush=True)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
