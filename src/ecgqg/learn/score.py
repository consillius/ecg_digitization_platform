"""C2 Scorer: run a trained ensemble over one shard split and write its prediction table
(design contract, sections 3 C2, 4.5 and 6.8).

    ecgqg score --runs runs/ens_v1/seed0 ... runs/ens_v1/seed4 --split calib \
                --out predictions/calib_ens_v1.parquet [--shards <dir>] [--machine <yaml>] [--model-id NAME]

Per region (PredictionRow): u = mean of the members' scalar outputs (the difficulty score),
sigma = their standard deviation (population, 0 for one member), error_map_pred = the members'
24-position maps averaged position by position, members = each member's u. An ablation is
scored the same way, as an ensemble of one.

Beside the table: <out>.report.json (the split's metrics against its labels, per-member
metrics, device, precision, member checksums, timing) and <out>.stamp.json (the inputs).
A table whose stamp records the same inputs is not recomputed, so a session can rerun the
step; --force recomputes.

Rules:
  - Every member must come from the same split, digitizer commit and renderer version as the
    shards being scored; a mismatch is refused (the split hash is what keeps a member's training
    records out of the scored split). The label table may differ: calibrating another device
    class labels its own digitization of the same pages (ADR-044). The report records whether
    the shards' label table is the one the members were trained with.
  - All members share one input definition (channels and size): each sample is decoded once
    and fed to every member through `model_input()`, the function the trainer used.
  - Precision follows the machine config (bf16 autocast on CUDA, as in validation). The run is
    deterministic: cuDNN autotuning and torch.compile are off, deterministic kernels are on, and
    the batch size is fixed, so rerunning reproduces every number exactly on the same machine.
  - The device class is recorded. Calibration (C3) must use scores from the device class the
    bundle will run on (section 7); this scorer only records it.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import ModelConfig, default_machine_file, load_machine_config
from .data import EvalDataset, ShardSplit
from .device import DeviceProfile
from .metrics import validation_metrics
from .model import Inspector

SCORER_VERSION = "1.0"
# provenance fields a member's training must share with the shards it scores
_MATCH = ("split_hash", "digitizer_commit", "renderer_version")


class ScoreError(RuntimeError):
    pass


def load_member(run: str | Path) -> dict[str, Any]:
    """A run directory (or its model.pt) -> {path, sha256, config, provenance, seed, state}."""
    from ecgqg.contracts import sha256_file

    path = Path(run)
    path = path / "model.pt" if path.is_dir() else path
    if not path.exists():
        raise ScoreError(f"{path}: no model.pt (is the run finished?)")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    return {"path": str(path), "sha256": sha256_file(path), "config": ModelConfig.model_validate(ck["config"]),
            "provenance": ck.get("provenance", {}), "seed": ck.get("seed"), "best_epoch": ck.get("best_epoch"),
            "val_metrics": ck.get("val_metrics", {}), "state": ck["model"]}


def check_members(members: list[dict[str, Any]], split: ShardSplit) -> None:
    """Refuse members that disagree with each other's input or with the shards' provenance."""
    if not members:
        raise ScoreError("no members")
    inp = members[0]["config"].input
    shards = split.manifest.provenance.model_dump() | {"labels_sha256": split.manifest.labels_sha256}
    for m in members:
        if m["config"].input != inp:
            raise ScoreError(f"{m['path']}: input {m['config'].input} differs from {members[0]['path']}: {inp}")
        for k in _MATCH:
            want, got = shards.get(k), m["provenance"].get(k)
            if want is not None and got != want:
                raise ScoreError(f"{m['path']}: trained with {k}={got!r}, the {split.manifest.split} shards "
                                 f"have {want!r}")


@torch.no_grad()
def predict(members: list[dict[str, Any]], split: ShardSplit, prof: DeviceProfile, batch: int,
            workers: int) -> tuple[np.ndarray, np.ndarray]:
    """(member scalars (M, N), member maps (M, N, 24)) in sample order."""
    nets = []
    for m in members:
        net = Inspector(m["config"], pretrained=False)
        net.load_state_dict(m["state"])
        nets.append(net.to(prof.device).eval())
    loader = DataLoader(EvalDataset(split, members[0]["config"].input), batch_size=batch, shuffle=False,
                        num_workers=workers, pin_memory=prof.cfg.pin_memory)
    us: list[list[np.ndarray]] = [[] for _ in nets]
    maps: list[list[np.ndarray]] = [[] for _ in nets]
    for x, _, _ in loader:
        x = prof.to_device(x)
        for k, net in enumerate(nets):
            with prof.autocast():
                s, mp = net(x)
            us[k].append(s.float().cpu().numpy())
            maps[k].append(mp.float().cpu().numpy())
    u = np.stack([np.concatenate(v) for v in us]).astype(np.float64)
    emap = np.stack([np.concatenate(v) for v in maps]).astype(np.float64)
    if u.shape[1] != split.n:
        raise ScoreError(f"scored {u.shape[1]} samples, the split has {split.n}")
    return u, emap


def _metrics(u: np.ndarray, emap: np.ndarray, split: ShardSplit, cfg: ModelConfig) -> dict[str, float]:
    v = cfg.validation
    out = validation_metrics(u, emap, split.log_error.astype(np.float64), split.error_map.astype(np.float64),
                             v.taus_mv, v.localisation_tau_mv)
    return {k: (None if isinstance(x, float) and math.isnan(x) else x) for k, x in out.items()}


def run(runs: list[str], split_name: str, out: str | Path, shards: str | None = None, machine: str | None = None,
        model_id: str | None = None, batch: int | None = None, workers: int | None = None,
        force: bool = False) -> int:
    from ecgqg.build.common import ServiceLog, is_fresh, provenance, write_json, write_stamp
    from ecgqg.contracts import PredictionRow, save_predictions, sha256_file

    log = ServiceLog("score")
    out = Path(out)
    try:
        members = [load_member(r) for r in runs]
        root = shards or members[0]["config"].data.shards
        mcfg = load_machine_config(machine or default_machine_file())
        split = ShardSplit(root, split_name, verify=mcfg.verify_shards)
        check_members(members, split)
    except (ScoreError, ValueError, FileNotFoundError) as exc:
        log.info(f"ERROR: {exc}")
        return 2
    model_id = model_id or Path(members[0]["path"]).parent.parent.name
    batch = batch or mcfg.eval_batch
    workers = mcfg.loader_workers if workers is None else workers
    prof = DeviceProfile.from_config(mcfg.model_copy(update={"compile": False, "cudnn_benchmark": False}))
    prof.deterministic()

    inputs = {"scorer_version": SCORER_VERSION, "code_sha256": sha256_file(__file__), "model_id": model_id,
              "members": [m["sha256"] for m in members], "split": split_name,
              "manifest_sha256": sha256_file(split.dir / "manifest.json"), "device_class": prof.device_class,
              "amp_dtype": mcfg.amp_dtype, "batch": batch}
    if not force and is_fresh(out, inputs):
        log.info(f"{out} is up to date ({split.n} regions); --force recomputes")
        return 0

    log.info(f"{model_id}: {len(members)} member(s) on {split.n} {split_name} regions, {prof.device} "
             f"{mcfg.amp_dtype}, batch {batch}, {workers} loader workers")
    t0 = time.monotonic()
    mu, mmap = predict(members, split, prof, batch, workers)
    secs = time.monotonic() - t0
    u, sigma, emap = mu.mean(axis=0), mu.std(axis=0), mmap.mean(axis=0)
    if not np.isfinite(mu).all() or not np.isfinite(mmap).all():
        log.info(f"ERROR: non-finite model output ({int((~np.isfinite(mu)).sum())} scalars)")
        return 1

    rows = [PredictionRow(image_id=split.image_id[i], region_id=split.region_id[i], split=split_name,
                          model_id=model_id, u=float(u[i]), sigma=float(sigma[i]),
                          error_map_pred=[float(v) for v in emap[i]], members=[float(v) for v in mu[:, i]])
            for i in range(split.n)]
    mp = split.manifest.provenance
    out.parent.mkdir(parents=True, exist_ok=True)
    save_predictions(rows, out, provenance(split_hash=mp.split_hash, renderer_version=mp.renderer_version,
                                           digitizer_commit=mp.digitizer_commit))
    cfg = members[0]["config"]
    report = {"scorer_version": SCORER_VERSION, "model_id": model_id, "split": split_name, "n": split.n,
              "manifest_n_samples": split.manifest.n_samples, "device": prof.describe(), "batch": batch,
              "seconds": round(secs, 1), "regions_per_s": round(split.n * len(members) / max(secs, 1e-9), 1),
              "ensemble": _metrics(u, emap, split, cfg), "sigma_mean": float(sigma.mean()),
              "labels": {"shards_labels_sha256": split.manifest.labels_sha256,
                         "same_as_training": all(m["provenance"].get("labels_sha256") == split.manifest.labels_sha256
                                                 for m in members)},
              "members": [{"path": m["path"], "sha256": m["sha256"], "seed": m["seed"], "best_epoch": m["best_epoch"],
                           "val_spearman": m["val_metrics"].get("spearman"),
                           **{f"{split_name}_{k}": v for k, v in _metrics(mu[j], mmap[j], split, cfg).items()
                              if k in ("spearman", "auroc@0.1")}}
                          for j, m in enumerate(members)]}
    write_json(out.parent / f"{out.name}.report.json", report)
    write_stamp(out, inputs)
    e = report["ensemble"]
    log.info(f"{model_id} {split_name}: Spearman {e['spearman']:.4f}, AUROC@0.1 {e.get('auroc@0.1')}, "
             f"{split.n} regions in {secs:.0f} s -> {out}")
    print(json.dumps({k: report[k] for k in ("model_id", "split", "n", "ensemble")}, indent=1))
    return 0

