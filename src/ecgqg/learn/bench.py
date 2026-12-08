"""Throughput measurements for C1 (Stage 0): the training step and the shard loader.

Both use the trainer's own pieces (DeviceProfile, Inspector, loss, optimiser groups, shard
dataset, sampler), so the numbers describe the code that will train, on the machine at hand.
"""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

import torch

from .config import TrainConfig, _merge, _read_yaml
from .device import DeviceProfile
from .model import Inspector, inspector_loss, param_groups


def _config(model_cfg: Path, machine_cfg: Path, model_over: dict, machine_over: dict) -> TrainConfig:
    m = _merge(_read_yaml(Path(model_cfg)), model_over)
    mc = _merge(_read_yaml(Path(machine_cfg)), machine_over)
    return TrainConfig.model_validate({"model": m, "machine": mc})


def train_step_rate(model_cfg: Path, machine_cfg: Path, size: list[int] | None = None, amp: str | None = None,
                    micro: int | None = None, channels_last: bool | None = None, steps: int = 10,
                    warmup: int = 3) -> dict[str, Any]:
    """Regions/s of a full training step (forward, loss, backward, clip, AdamW) on synthetic
    inputs. An out-of-memory error is reported as {"oom": True}, not raised."""
    mo = {"input": {"size": size}} if size else {}
    mco = {k: v for k, v in (("amp_dtype", amp), ("micro_batch", micro), ("channels_last", channels_last))
           if v is not None}
    cfg = _config(model_cfg, machine_cfg, mo, mco)
    micro_b = cfg.machine.micro_batch
    prof = DeviceProfile.from_config(cfg.machine)
    out: dict[str, Any] = {"backbone": cfg.model.model.backbone, "size": list(cfg.model.input.size),
                           "amp": cfg.machine.amp_dtype, "micro_batch": micro_b,
                           "channels_last": cfg.machine.channels_last, "device": str(prof.device)}
    try:
        prof.reset_peak_memory()
        rate, finite = _measure(cfg, prof, steps, warmup)
        out.update(regions_per_s=rate, finite=finite, peak_mem_gb=prof.peak_memory_gb(), oom=False)
    except torch.OutOfMemoryError:
        out.update(oom=True, regions_per_s=0.0)
    finally:
        gc.collect()
        prof.release_memory()
    return out


def _measure(cfg: TrainConfig, prof: DeviceProfile, steps: int, warmup: int) -> tuple[float, bool]:
    micro_b = cfg.machine.micro_batch
    model = Inspector(cfg.model, pretrained=False).to(prof.device, memory_format=prof.memory_format).train()
    o = cfg.model.optim
    opt = torch.optim.AdamW(param_groups(model, o.lr_backbone, o.lr_heads, o.weight_decay, False),
                            **({"fused": True} if cfg.machine.fused_optimizer else {}))
    scaler = prof.grad_scaler()
    forward = prof.maybe_compile(model)
    x = torch.randint(0, 256, (micro_b, len(cfg.model.input.channels), *cfg.model.input.size), dtype=torch.uint8)
    x = prof.to_device(x).contiguous(memory_format=prof.memory_format)
    y, ym = prof.to_device(torch.randn(micro_b)), prof.to_device(torch.randn(micro_b, 24))

    def step() -> torch.Tensor:
        with prof.autocast():
            s, mp = forward(x)
        loss, _, _ = inspector_loss(s, mp, y, ym, cfg.model.loss)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        return loss.detach()

    for _ in range(warmup):
        step()
    prof.synchronize()
    t = time.perf_counter()
    losses = torch.stack([step() for _ in range(steps)])
    prof.synchronize()
    return micro_b * steps / (time.perf_counter() - t), bool(torch.isfinite(losses).all())


def loader_rate(model_cfg: Path, machine_cfg: Path, shards: Path, n_regions: int = 20000,
                warmup_s: float = 15.0, measure_s: float = 20.0) -> dict[str, Any]:
    """Regions/s the shard loader delivers with the machine's worker count (no GPU work):
    decode, augmentation and resize, exactly as in training. Batches during the first
    `warmup_s` are discarded: spawned workers start one by one (each imports torch and OpenCV),
    and timing from the first batch measured start-up, not throughput (55 vs 716 regions/s
    on the Mac with 5 workers)."""
    from torch.utils.data import DataLoader

    from .data import EpochSampler, ShardSplit, TrainDataset, loader_options

    cfg = _config(model_cfg, machine_cfg, {}, {})
    m = cfg.machine
    split = ShardSplit(shards, "train", verify=False)
    sampler = EpochSampler(split.error_mv, cfg.model.sampling, n_regions, seed=0)
    dl = DataLoader(TrainDataset(split, cfg.model.input, cfg.model.augment, 0), batch_size=cfg.micro_batch,
                    sampler=sampler, **loader_options(m, persistent=False))
    t0 = time.perf_counter()
    t, n = None, 0
    for x, _, _ in dl:
        now = time.perf_counter()
        if t is None:
            if now - t0 >= warmup_s:
                t = now
            continue
        n += len(x)
        if now - t >= measure_s:
            break
    if t is None or n == 0:
        raise ValueError(f"n_regions={n_regions} ran out during the {warmup_s} s warm-up; raise it")
    return {"workers": m.loader_workers, "threads": m.loader_threads,
            "regions_per_s": n / (time.perf_counter() - t), "regions": n}
