"""C1 Trainer: train one member of the failure-predictor ensemble from one config and one seed.

    ecgqg train --config configs/model.yaml [--machine configs/machine/mps.yaml] --seed 0
                --out runs/<name> [--shards <dir>]

The run directory (owned data):
    config.yaml          the fully resolved model + machine configuration, and the seed
    provenance.json      shard manifests' provenance, versions, device, code commit
    status.json          running | finished (reason) | stopped_nonfinite | refused
    checkpoints/last.pt  everything needed to resume (written atomically)
    checkpoints/best.pt  weights of the best validation epoch
    model.pt             final weights (the best epoch) with their metadata, for C2 and C4
    metrics_steps.csv    per logging interval: losses, grad norm, learning rates, regions/s
    metrics_epochs.csv   per epoch: train loss and every validation metric
    tb/                  the same scalars for TensorBoard

Rules (section 3 C1, section 6.6):
  - Model selection maximises validation Spearman rho; AUROC at each tau is reported.
  - At most max_epochs epochs or max_hours of wall time, whichever comes first; stop after
    `patience` epochs without a rho gain; keep the best checkpoint.
  - A non-finite loss stops the run at once. Nothing is saved after it, so checkpoints/last.pt
    is the last good state.
  - Any run resumes from checkpoints/last.pt, mid-epoch included, with the same data stream.
    A resume with a different model config or seed is refused; a different machine config
    is allowed (it changes speed, not results) and recorded.
"""

from __future__ import annotations

import csv
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from ecgqg.build.common import ServiceLog
from ecgqg.contracts import current_code_commit
from ecgqg.contracts._base import write_json
from ecgqg.core import codec
from ecgqg.core.renderer import RENDERER_VERSION

from .config import TrainConfig, dump, load_train_config
from .data import EpochSampler, EvalDataset, ShardSplit, TrainDataset, loader_options
from .device import DeviceProfile
from .metrics import validation_metrics
from .model import Inspector, inspector_loss, param_groups

EXIT_OK, EXIT_REFUSED, EXIT_NONFINITE, EXIT_STOPPED = 0, 3, 4, 5


class NonFiniteLoss(RuntimeError):
    pass


class _StopRequested(Exception):
    """SIGINT or SIGTERM arrived; the step in progress finished and last.pt was written."""


@dataclass
class State:
    epoch: int = 0                     # current epoch (0-based)
    step_in_epoch: int = 0             # optimiser steps done in the current epoch
    global_step: int = 0
    elapsed_s: float = 0.0             # wall time of all run segments so far
    best_rho: float = -math.inf
    best_epoch: int = -1
    bad_epochs: int = 0
    epoch_loss_sum: float = 0.0        # running train loss of the current epoch (survives a resume)
    epoch_regions: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)


def _atomic_torch_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def lr_lambda(warmup: int, total: int, final_fraction: float):  # type: ignore[no-untyped-def]
    """Linear warm-up to the peak, then cosine decay to final_fraction of the peak (section 6.6)."""
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        p = min(1.0, (step - warmup) / max(1, total - warmup))
        return final_fraction + (1 - final_fraction) * 0.5 * (1 + math.cos(math.pi * p))
    return f


class _Csv:
    def __init__(self, path: Path, fields: list[str]) -> None:
        self.path, self.fields = path, fields
        if not path.exists():
            with open(path, "w", newline="") as fh:
                csv.writer(fh).writerow(fields)

    def write(self, row: dict[str, Any]) -> None:
        with open(self.path, "a", newline="") as fh:
            csv.writer(fh).writerow([row.get(k, "") for k in self.fields])


class Trainer:
    def __init__(self, cfg: TrainConfig, seed: int, out: str | Path, shards: str | Path | None = None,
                 log: ServiceLog | None = None) -> None:
        self.cfg, self.seed, self.out = cfg, seed, Path(out)
        self.shards = Path(shards or cfg.model.data.shards)
        self.log = log or ServiceLog("train")
        self.state = State()

    # ------------------------------------------------------------ run directory
    def _check_run_dir(self) -> int | None:
        cfg_path = self.out / "config.yaml"
        if not cfg_path.exists():
            return None
        old = yaml.safe_load(cfg_path.read_text())
        new = yaml.safe_load(dump(self.cfg))
        if old.get("model") != new["model"] or old.get("seed") != self.seed:
            self.log.event("refused", echo=f"REFUSED: {self.out} holds a run with a different model config or "
                                           f"seed; use another --out", out=str(self.out))
            return EXIT_REFUSED
        if old.get("machine") != new["machine"]:
            self.log.info(f"resuming with a different machine config ({old['machine'].get('name')} -> "
                          f"{new['machine']['name']}); results-affecting settings are unchanged")
        status = self.out / "status.json"
        if status.exists() and json.loads(status.read_text()).get("state") == "finished":
            self.log.info(f"{self.out} is already finished; nothing to do")
            return EXIT_OK
        return None

    def _status(self, state: str, **extra: Any) -> None:
        write_json(self.out / "status.json", {"state": state, "epoch": self.state.epoch,
                                              "global_step": self.state.global_step,
                                              "best_epoch": self.state.best_epoch,
                                              "best_spearman": self.state.best_rho, **extra})

    # ------------------------------------------------------------ setup
    def _load_data(self) -> None:
        verify = self.cfg.machine.verify_shards
        self.train_split = ShardSplit(self.shards, "train", verify)
        self.val_split = ShardSplit(self.shards, "val", verify)
        a, b = self.train_split.manifest, self.val_split.manifest
        for f in ("split_hash", "renderer_version", "digitizer_commit"):
            if getattr(a.provenance, f) != getattr(b.provenance, f):
                raise ValueError(f"train and val shards disagree on {f}")
        if a.labels_sha256 != b.labels_sha256:
            raise ValueError("train and val shards were cut from different label tables")
        if self.train_split.n == 0 or self.val_split.n == 0:
            raise ValueError("train and val shards must both hold samples")
        n_fit = self.cfg.model.schedule.overfit_regions
        if n_fit:                    # capacity check: train and validate on the same fixed regions
            if n_fit > self.train_split.n:
                raise ValueError(f"overfit_regions {n_fit} > {self.train_split.n} train regions")
            pick = np.sort(np.random.default_rng([self.seed, 0x0F17]).permutation(self.train_split.n)[:n_fit])
            self.train_split = self.train_split.subset(pick)
            self.val_split = self.train_split

    def _build(self, resuming: bool) -> None:
        cfg, m = self.cfg, self.cfg.machine
        self.prof = DeviceProfile.from_config(m)
        self.prof.seed(self.seed)
        self.model = Inspector(cfg.model, pretrained=False if resuming else None)
        self.model.to(self.prof.device, memory_format=self.prof.memory_format)
        o = cfg.model.optim
        groups = param_groups(self.model, o.lr_backbone, o.lr_heads, o.weight_decay, o.decay_norm_and_bias)
        self.opt = torch.optim.AdamW(groups, **({"fused": True} if m.fused_optimizer else {}))
        self.steps_per_epoch = cfg.model.schedule.epoch_regions // o.batch
        total = cfg.model.schedule.max_epochs * self.steps_per_epoch
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lr_lambda(o.warmup_steps, total,
                                                                           o.final_lr_fraction))
        self.scaler = self.prof.grad_scaler()
        self.forward = self.prof.maybe_compile(self.model)
        # Each loader draws its worker base seed from its own generator, never from the global RNG:
        # the global RNG drives dropout only, so a resumed run continues the same dropout stream.
        # (Augmentation does not use worker seeds; it is keyed by (seed, epoch, position).)
        common = loader_options(m)
        self.sampler = EpochSampler(self.train_split.error_mv, cfg.model.sampling,
                                    self.steps_per_epoch * o.batch, self.seed)
        self.train_loader = DataLoader(TrainDataset(self.train_split, cfg.model.input, cfg.model.augment, self.seed),
                                       batch_size=self.cfg.micro_batch, sampler=self.sampler,
                                       generator=torch.Generator().manual_seed(self.seed), **common)
        self.val_loader = DataLoader(EvalDataset(self.val_split, cfg.model.input), batch_size=m.eval_batch,
                                     shuffle=False, generator=torch.Generator().manual_seed(self.seed), **common)

    def _provenance(self) -> dict[str, Any]:
        import timm

        man = self.train_split.manifest
        return {"seed": self.seed, "split_hash": man.provenance.split_hash,
                "digitizer_commit": man.provenance.digitizer_commit, "renderer_version": RENDERER_VERSION,
                "codec_version": codec.CODEC_VERSION, "labels_sha256": man.labels_sha256,
                "shards": str(self.shards.resolve()), "n_train": self.train_split.n, "n_val": self.val_split.n,
                "train_hard_share": self.sampler.natural_hard_share, "code_commit": current_code_commit(),
                "timm": timm.__version__, **self.prof.describe()}

    # ------------------------------------------------------------ checkpoints
    def _save_last(self) -> None:
        _atomic_torch_save({"model": self.model.state_dict(), "opt": self.opt.state_dict(),
                            "sched": self.sched.state_dict(), "scaler": self.scaler.state_dict(),
                            "state": asdict(self.state), "rng": self.prof.rng_state(), "seed": self.seed},
                           self.out / "checkpoints" / "last.pt")
        self._last_save = time.monotonic()

    def _load_last(self) -> None:
        ck = torch.load(self.out / "checkpoints" / "last.pt", map_location="cpu", weights_only=True)
        self.model.load_state_dict(ck["model"])
        self.opt.load_state_dict(ck["opt"])
        self.sched.load_state_dict(ck["sched"])
        self.scaler.load_state_dict(ck["scaler"])
        self.state = State(**ck["state"])
        self.prof.set_rng_state(ck["rng"])

    def _save_final(self, reason: str) -> None:
        best = self.out / "checkpoints" / "best.pt"
        ck = torch.load(best, map_location="cpu", weights_only=True) if best.exists() else \
            {"model": self.model.state_dict(), "epoch": self.state.epoch, "metrics": {}}
        _atomic_torch_save({"model": ck["model"], "config": yaml.safe_load(dump(self.cfg))["model"],
                            "seed": self.seed, "best_epoch": ck["epoch"], "val_metrics": ck["metrics"],
                            "provenance": self._provenance(), "stop_reason": reason}, self.out / "model.pt")

    # ------------------------------------------------------------ validation
    @torch.no_grad()
    def validate(self) -> dict[str, float]:
        self.model.eval()
        preds, maps, ys, yms, losses = [], [], [], [], []
        for x, y, ym in self.val_loader:
            x = self.prof.to_device(x).contiguous(memory_format=self.prof.memory_format)
            with self.prof.autocast():
                s, m = self.forward(x)
            s, m = s.float().cpu(), m.float().cpu()
            loss, _, _ = inspector_loss(s, m, y, ym, self.cfg.model.loss)
            losses.append(float(loss) * len(y))
            preds.append(s.numpy())
            maps.append(m.numpy())
            ys.append(y.numpy())
            yms.append(ym.numpy())
        self.model.train()
        self.prof.empty_cache()
        v = self.cfg.model.validation
        out = validation_metrics(np.concatenate(preds), np.concatenate(maps), np.concatenate(ys),
                                 np.concatenate(yms), v.taus_mv, v.localisation_tau_mv)
        out["loss"] = sum(losses) / out["n"]
        return out

    # ------------------------------------------------------------ the loop
    def run(self) -> int:
        self.out.mkdir(parents=True, exist_ok=True)
        early = self._check_run_dir()
        if early is not None:
            return early
        resuming = (self.out / "checkpoints" / "last.pt").exists()
        self._load_data()
        self._build(resuming)
        if resuming:
            self._load_last()
            self.log.info(f"resuming {self.out} at epoch {self.state.epoch}, step {self.state.step_in_epoch} "
                          f"(global {self.state.global_step})")
        (self.out / "config.yaml").write_text(yaml.safe_dump({**yaml.safe_load(dump(self.cfg)), "seed": self.seed},
                                                             sort_keys=False))
        write_json(self.out / "provenance.json", self._provenance())
        steps_csv = _Csv(self.out / "metrics_steps.csv", ["global_step", "epoch", "step_in_epoch", "loss",
                                                          "loss_scalar", "loss_map", "grad_norm", "lr_backbone",
                                                          "lr_heads", "regions_per_s", "elapsed_s", "mem_gb"])
        v = self.cfg.model.validation
        val_keys = ["spearman", *[f"auroc@{t}" for t in v.taus_mv], f"hit@{v.localisation_tau_mv}", "loss",
                    "mae_log", "map_mae_log"]
        epochs_csv = _Csv(self.out / "metrics_epochs.csv", ["epoch", "global_step", "train_loss", "elapsed_s",
                                                            *[f"val_{k}" for k in val_keys], "best"])
        tb = _tensorboard(self.out / "tb")
        self._status("running")
        self.log.event("start", echo=f"seed {self.seed} on {self.prof.describe()}; {self.train_split.n} train / "
                                     f"{self.val_split.n} val regions; {self.steps_per_epoch} steps x "
                                     f"{self.cfg.model.optim.batch} per epoch ({self.cfg.accum_steps} x "
                                     f"{self.cfg.micro_batch}); hard share "
                                     f"{self.sampler.natural_hard_share:.2f} natural",
                       provenance=self._provenance())
        old_handlers = self._install_stop_handlers()
        try:
            reason = self._loop(steps_csv, epochs_csv, tb, val_keys)
        except NonFiniteLoss as exc:
            self._status("stopped_nonfinite", message=str(exc))
            self.log.event("nonfinite", echo=f"STOPPED: {exc}; checkpoints/last.pt is the last good state")
            return EXIT_NONFINITE
        except _StopRequested:
            st = self.state
            self._status("stopped", message="stop requested (SIGINT/SIGTERM); run the same command to resume")
            self.log.event("stopped", echo=f"stopped on request at epoch {st.epoch}, step {st.step_in_epoch} "
                                           f"(global {st.global_step}); checkpoints/last.pt written; the same "
                                           f"command resumes")
            return EXIT_STOPPED
        finally:
            self._restore_handlers(old_handlers)
            if tb is not None:
                tb.close()
        self._save_final(reason)
        self._status("finished", reason=reason)
        self.log.event("finished", echo=f"finished ({reason}): best epoch {self.state.best_epoch}, "
                                        f"val Spearman {self.state.best_rho:.4f}", reason=reason)
        return EXIT_OK

    def _install_stop_handlers(self) -> dict:
        """SIGINT / SIGTERM ask for a clean stop: the trainer finishes the optimiser step in
        progress, writes last.pt and exits with EXIT_STOPPED. Resuming from there is the same as
        resuming from a periodic checkpoint (ADR-030), so a planned stop loses no work."""
        import signal
        import threading

        self.stop_requested = False
        if threading.current_thread() is not threading.main_thread():
            return {}

        def ask(signum, frame):  # type: ignore[no-untyped-def]
            self.stop_requested = True
            self.log.info(f"signal {signum}: finishing this step, writing the checkpoint, then stopping")

        old = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
        for sig in old:
            signal.signal(sig, ask)
        return old

    @staticmethod
    def _restore_handlers(old: dict) -> None:
        import signal

        for sig, h in old.items():
            signal.signal(sig, h)

    def _loop(self, steps_csv: _Csv, epochs_csv: _Csv, tb: Any, val_keys: list[str]) -> str:
        cfg, st = self.cfg, self.state
        sch, m = cfg.model.schedule, cfg.machine
        accum, batch = cfg.accum_steps, cfg.model.optim.batch
        params = [p for p in self.model.parameters() if p.requires_grad]
        seg_start = time.monotonic()
        base_elapsed = st.elapsed_s
        self._last_save = time.monotonic()
        reason = "max_epochs"
        while st.epoch < sch.max_epochs:
            self.sampler.set_epoch(st.epoch, st.step_in_epoch * batch)
            self.model.train()
            run = {"loss": 0.0, "ls": 0.0, "lm": 0.0, "gn": 0.0, "n": 0, "steps": 0}
            t_log, regions_log = time.monotonic(), 0
            pending: list[torch.Tensor] = []     # (loss, scalar loss, map loss) of this step's micro-batches
            timed_out = False
            for x, y, ym in self.train_loader:
                x = self.prof.to_device(x).contiguous(memory_format=self.prof.memory_format)
                y, ym = self.prof.to_device(y), self.prof.to_device(ym)
                with self.prof.autocast():
                    s, mp = self.forward(x)
                loss, ls, lm = inspector_loss(s, mp, y, ym, cfg.model.loss)
                self.scaler.scale(loss / accum).backward()
                pending.append(torch.stack([loss.detach(), ls.detach(), lm.detach()]))
                if len(pending) < accum:
                    continue
                # one device sync per optimiser step; nothing has touched the weights yet
                lv, lsv, lmv = torch.stack(pending).mean(0).tolist()
                pending.clear()
                where = f"epoch {st.epoch}, step {st.step_in_epoch}, global step {st.global_step}"
                if not math.isfinite(lv):
                    raise NonFiniteLoss(f"loss {lv} at {where}")
                self.scaler.unscale_(self.opt)
                gn = float(torch.nn.utils.clip_grad_norm_(params, cfg.model.optim.grad_clip))
                if not math.isfinite(gn) and not self.scaler.is_enabled():
                    raise NonFiniteLoss(f"gradient norm {gn} at {where}")
                n = len(y) * accum
                run["loss"] += lv * n
                run["ls"] += lsv * n
                run["lm"] += lmv * n
                run["n"] += n
                st.epoch_loss_sum += lv * n
                st.epoch_regions += n
                regions_log += n
                self.scaler.step(self.opt)
                self.scaler.update()
                self.opt.zero_grad(set_to_none=True)
                self.sched.step()
                st.global_step += 1
                st.step_in_epoch += 1
                run["gn"] += gn if math.isfinite(gn) else 0.0
                run["steps"] += 1
                now = time.monotonic()
                st.elapsed_s = base_elapsed + now - seg_start
                if st.global_step % m.log_every_steps == 0 or st.step_in_epoch == self.steps_per_epoch:
                    row = {"global_step": st.global_step, "epoch": st.epoch, "step_in_epoch": st.step_in_epoch,
                           "loss": run["loss"] / run["n"], "loss_scalar": run["ls"] / run["n"],
                           "loss_map": run["lm"] / run["n"], "grad_norm": run["gn"] / max(run["steps"], 1),
                           "lr_backbone": self._lr("backbone"), "lr_heads": self._lr("heads"),
                           "regions_per_s": regions_log / max(now - t_log, 1e-9), "elapsed_s": st.elapsed_s,
                           "mem_gb": self.prof.peak_memory_gb()}
                    steps_csv.write(row)
                    _tb_write(tb, "train", row, st.global_step)
                    self.log.event("step", echo=f"ep {st.epoch} step {st.step_in_epoch}/{self.steps_per_epoch} "
                                                f"loss {row['loss']:.4f} {row['regions_per_s']:.0f} reg/s", **row)
                    run = {"loss": 0.0, "ls": 0.0, "lm": 0.0, "gn": 0.0, "n": 0, "steps": 0}
                    t_log, regions_log = time.monotonic(), 0
                if getattr(self, "stop_requested", False):
                    self._save_last()
                    raise _StopRequested
                if (now - self._last_save) / 60 >= m.checkpoint_every_min:
                    self._save_last()
                if st.elapsed_s / 3600 >= sch.max_hours:
                    timed_out = True
                    break
            # end of epoch (or time limit): validate, keep the best, checkpoint
            val = self.validate()
            st.elapsed_s = base_elapsed + time.monotonic() - seg_start
            improved = val["spearman"] > st.best_rho
            if improved:
                st.best_rho, st.best_epoch, st.bad_epochs = val["spearman"], st.epoch, 0
                _atomic_torch_save({"model": self.model.state_dict(), "epoch": st.epoch, "metrics": val},
                                   self.out / "checkpoints" / "best.pt")
            else:
                st.bad_epochs += 1
            row = {"epoch": st.epoch, "global_step": st.global_step,
                   "train_loss": st.epoch_loss_sum / max(st.epoch_regions, 1),
                   "elapsed_s": st.elapsed_s, **{f"val_{k}": val.get(k) for k in val_keys}, "best": improved}
            st.history.append(row)
            epochs_csv.write(row)
            _tb_write(tb, "val", {k: val.get(k) for k in val_keys}, st.global_step)
            self.log.event("epoch", echo=f"epoch {st.epoch}: train loss {row['train_loss']:.4f}, val Spearman "
                                         f"{val['spearman']:.4f}, AUROC@0.1 {val.get('auroc@0.1', float('nan')):.3f}"
                                         f"{' (best)' if improved else ''}", **row)
            if timed_out:
                reason = "time_limit"
                self._save_last()
                break
            st.epoch += 1
            st.step_in_epoch = 0
            st.epoch_loss_sum, st.epoch_regions = 0.0, 0
            self._save_last()
            self._status("running")
            if st.bad_epochs >= sch.patience:
                reason = "early_stopped"
                break
        return reason

    def _lr(self, part: str) -> float:
        for g in self.opt.param_groups:
            if g["name"].startswith(part):
                return float(g["lr"])
        return math.nan


def _tensorboard(path: Path):  # type: ignore[no-untyped-def]
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        return None
    return SummaryWriter(str(path))


def _tb_write(tb: Any, prefix: str, row: dict[str, Any], step: int) -> None:
    if tb is None:
        return
    for k, v in row.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v is not None and math.isfinite(v):
            tb.add_scalar(f"{prefix}/{k}", v, step)


def run(config: str, seed: int, out: str, machine: str | None = None, shards: str | None = None) -> int:
    log = ServiceLog("train")
    cfg = load_train_config(config, machine)
    log.info(f"model config {config} ({cfg.model.name}), machine config {cfg.machine.name}, seed {seed}")
    return Trainer(cfg, seed, out, shards, log).run()
