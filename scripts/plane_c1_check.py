"""C1 real-data check: every trainer guarantee, measured on the runs in data/plane_c_real.

    python scripts/plane_c1_check.py --dir data/plane_c_real

Expects (see results.md, plane C, C1 for the commands that make them; configs in configs/checks/):
  run_mps/        c1_check.yaml on MPS, SIGKILLed mid-epoch 2 and resumed with another machine file
  run_mps_ref/    the same model config and seed, uninterrupted
  xdev_<m>/       the first optimiser steps of the same model config on cpu, mps fp32, mps bf16
  bench_mps.json  scripts/c1_bench.py on this machine
Writes c1_report.json beside them and exits 1 if any check fails.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from torch.utils.data import DataLoader

from ecgqg.contracts import load_shard_manifest
from ecgqg.learn.config import ROOT, MachineConfig, ModelConfig, load_machine_config
from ecgqg.learn.data import EvalDataset, ShardSplit
from ecgqg.learn.device import DeviceProfile
from ecgqg.learn.metrics import validation_metrics
from ecgqg.learn.model import Inspector


def _rows(p: Path) -> list[dict]:
    with open(p) as fh:
        return list(csv.DictReader(fh))


def _ck(p: Path) -> dict:
    return torch.load(p, map_location="cpu", weights_only=True)


def predict(model_pt: Path, shards: Path, machine: MachineConfig) -> tuple[np.ndarray, ...]:
    ck = _ck(model_pt)
    cfg = ModelConfig.model_validate(ck["config"])
    prof = DeviceProfile.from_config(machine)
    m = Inspector(cfg, pretrained=False)
    m.load_state_dict(ck["model"])
    m.to(prof.device).eval()
    split = ShardSplit(shards, "val")
    preds, maps, ys, yms = [], [], [], []
    with torch.no_grad():
        for x, y, ym in DataLoader(EvalDataset(split, cfg.input), batch_size=machine.eval_batch, num_workers=2):
            with prof.autocast():
                s, mp = m(prof.to_device(x))
            preds.append(s.float().cpu().numpy())
            maps.append(mp.float().cpu().numpy())
            ys.append(y.numpy())
            yms.append(ym.numpy())
    return tuple(np.concatenate(v) for v in (preds, maps, ys, yms))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/plane_c_real")
    a = ap.parse_args()
    d = Path(a.dir)
    checks: list[dict] = []

    def check(name: str, ok: bool, **detail) -> None:  # type: ignore[no-untyped-def]
        checks.append({"check": name, "ok": bool(ok), **detail})
        print(f"[{'PASS' if ok else 'FAIL'}] {name}  {json.dumps(detail, default=str)}")

    run, ref = d / "run_mps", d / "run_mps_ref"
    status = json.loads((run / "status.json").read_text())
    files = ["config.yaml", "provenance.json", "status.json", "checkpoints/last.pt", "checkpoints/best.pt",
             "model.pt", "metrics_steps.csv", "metrics_epochs.csv"]
    check("run directory is complete", all((run / f).exists() for f in files) and any((run / "tb").iterdir()),
          missing=[f for f in files if not (run / f).exists()])
    check("run finished by a stopping rule", status["state"] == "finished" and
          status["reason"] in ("early_stopped", "max_epochs", "time_limit"), status=status)

    ep = _rows(run / "metrics_epochs.csv")
    rhos = [float(r["val_spearman"]) for r in ep]
    best = int(np.argmax(rhos))
    check("model selection keeps the epoch of highest validation Spearman",
          status["best_epoch"] == best and _ck(run / "model.pt")["best_epoch"] == best, rhos=rhos, best=best)
    patience = 3
    check("early stop after `patience` epochs without a gain",
          status["reason"] != "early_stopped" or len(rhos) - 1 - best == patience, epochs=len(rhos))
    check("the inspector learns (best val Spearman > epoch 0, AUROC@0.1 > 0.5)",
          max(rhos) > rhos[0] and float(ep[best]["val_auroc@0.1"]) > 0.5,
          spearman_epoch0=rhos[0], spearman_best=max(rhos), auroc_best=float(ep[best]["val_auroc@0.1"]))

    steps = _rows(run / "metrics_steps.csv")
    gs = [int(r["global_step"]) for r in steps]
    check("no optimiser step lost or repeated across the kill (global steps strictly increase)",
          gs == sorted(set(gs)) and status["global_step"] == len(rhos) * 25, last=gs[-1])

    a_w, b_w = _ck(ref / "checkpoints" / "last.pt")["model"], _ck(run / "checkpoints" / "last.pt")["model"]
    same = all(torch.equal(a_w[k], b_w[k]) for k in a_w)
    ra, rb = _rows(ref / "metrics_epochs.csv"), _rows(run / "metrics_epochs.csv")
    check("SIGKILL + resume (different machine file) = uninterrupted run, bit for bit", same and
          [r["val_spearman"] for r in ra] == [r["val_spearman"] for r in rb] and
          [r["train_loss"] for r in ra] == [r["train_loss"] for r in rb])

    cfg = (run / "config.yaml").read_text()
    prov = json.loads((run / "provenance.json").read_text())
    man = load_shard_manifest(ROOT / "data/plane_b_real/shards/train/manifest.json")
    check("provenance names the shards, labels and device",
          prov["labels_sha256"] == man.labels_sha256 and prov["split_hash"] == man.provenance.split_hash and
          prov["device_class"] == "mps" and "seed: 0" in cfg, device=prov["device"], code_commit=prov["code_commit"])

    r = subprocess.run([sys.executable, "-m", "ecgqg.cli", "train", "--config",
                        str(ROOT / "configs/checks/c1_check.yaml"), "--seed", "1", "--out", str(run)],
                       capture_output=True, text=True)
    check("resume with another seed is refused", r.returncode == 3, exit=r.returncode)

    # -- the same weights on every device
    shards = ROOT / "data/plane_b_real/shards"
    machines = {"cpu_fp32": load_machine_config(ROOT / "configs/machine/cpu.yaml"),
                "mps_fp32": load_machine_config(ROOT / "configs/machine/mps.yaml").model_copy(
                    update={"amp_dtype": "fp32"}),
                "mps_bf16": load_machine_config(ROOT / "configs/machine/mps.yaml")}
    out = {}
    for name, mc in machines.items():
        out[name] = predict(run / "model.pt", shards, mc)
    p0 = out["cpu_fp32"][0]
    xdev = {}
    for name, (p, mp, y, ym) in out.items():
        v = validation_metrics(p, mp, y, ym, [0.05, 0.1, 0.2], 0.1)
        xdev[name] = {"spearman": v["spearman"], "auroc@0.1": v["auroc@0.1"],
                      "max_abs_diff_vs_cpu": float(np.abs(p - p0).max()),
                      "rank_corr_vs_cpu": float(spearmanr(p, p0).statistic)}
    stored = _ck(run / "model.pt")["val_metrics"]["spearman"]
    check("the trained weights give the same validation result on CPU and MPS",
          xdev["mps_fp32"]["max_abs_diff_vs_cpu"] < 1e-3 and xdev["mps_bf16"]["rank_corr_vs_cpu"] > 0.99 and
          abs(xdev["mps_bf16"]["spearman"] - stored) < 1e-6, devices=xdev, stored_spearman=stored)

    # -- the same training code on every device: first optimiser steps
    traj = {}
    for name in ("cpu_log1", "mps_fp32_log1", "mps_bf16_log1"):
        f = d / f"xdev_{name}" / "metrics_steps.csv"
        traj[name] = [float(r["loss"]) for r in _rows(f)][:10] if f.exists() else []
    n = min(len(v) for v in traj.values())
    if n:
        gap = {k: float(np.max(np.abs(np.array(v[:n]) - np.array(traj["cpu_log1"][:n])) /
                               np.array(traj["cpu_log1"][:n]))) for k, v in traj.items()}
    check("same model config, three machine files: the first training steps agree",
          n >= 5 and max(gap.values()) < 0.05, steps=n, losses=traj, max_rel_gap_vs_cpu=gap if n else None)

    bench = json.loads((d / "bench_mps.json").read_text())
    tput = [float(r["regions_per_s"]) for r in steps[2:]]
    report = {"checks": checks, "passed": sum(c["ok"] for c in checks), "total": len(checks),
              "throughput": {"train_regions_per_s_median": float(np.median(tput)), "bench_mps": bench},
              "epochs": ep}
    (d / "c1_report.json").write_text(json.dumps(report, indent=2, default=str))
    print(f"{report['passed']}/{report['total']} checks pass")
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    sys.exit(main())
