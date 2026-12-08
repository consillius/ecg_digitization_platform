"""Shard dataset, hard-case sampler and augmentation for the trainer (sections 6.6 and 6.7).

Samples are read by byte offset through B5's samples.parquet and decoded with the shared
lead-input codec, so the trainer sees exactly what the shard writer stored (ADR-026).

Determinism (ADR-030). An epoch's sample order is a function of (seed, epoch) only, and
each sample's augmentation is drawn from a generator seeded with (seed, epoch, position).
The data stream is therefore the same for any number of loader workers, on any machine,
and a run resumed mid-epoch continues with exactly the samples it would have seen.

`model_input()` (channel selection, then resize to the configured input size) is the one
function that turns a 6 x 384 x 768 lead input into the model's input. The scorer (C2) and
the runtime inspector (D4) must call it too.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from ecgqg.contracts import Provenance, ShardManifest, load_shard_manifest
from ecgqg.core import codec
from ecgqg.core.renderer import RENDERER_VERSION

from .config import AugmentSection, InputSection, MachineConfig, SamplingSection

RGB_FILL, OVERLAY_FILL = 255, 0          # translation fill: white paper, empty overlay


# ------------------------------------------------------------------ loader settings (machine config)
def init_worker(threads: int | None, _worker_id: int) -> None:
    """Loader worker start-up: OpenCV's thread count, if the machine config sets one. With many
    workers, OpenCV's default (one thread per core in every worker) can oversubscribe the CPU.
    Workers ignore SIGINT: a Ctrl-C reaches the whole process group, and the trainer decides
    when to stop (it finishes the step and checkpoints); a worker that quit would break that."""
    import signal

    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if threads is not None:
        cv2.setNumThreads(threads)


def loader_options(m: MachineConfig, persistent: bool = True) -> dict[str, Any]:
    """DataLoader keyword arguments from the machine config: the same for training and benchmarks."""
    from functools import partial

    w = m.loader_workers
    return {"num_workers": w, "pin_memory": m.pin_memory, "persistent_workers": persistent and w > 0,
            **({"prefetch_factor": m.prefetch_factor, "worker_init_fn": partial(init_worker, m.loader_threads)}
               if w > 0 else {})}


# ------------------------------------------------------------------ the model's input
def model_input(tensor: np.ndarray, spec: InputSection) -> np.ndarray:
    """6 x 384 x 768 uint8 lead input -> len(channels) x H x W uint8 model input."""
    x = tensor[spec.channels]
    h, w = spec.size
    if x.shape[1:] != (h, w):
        x = np.stack([cv2.resize(c, (w, h), interpolation=cv2.INTER_AREA) for c in x])
    return np.ascontiguousarray(x)


# ------------------------------------------------------------------ augmentation (section 6.7)
def augment(x: np.ndarray, rng: np.random.Generator, cfg: AugmentSection) -> np.ndarray:
    """x: 6 x H x W uint8 lead input. Appearance changes on RGB only; one translation for all six
    channels. Never flips, rotates or rescales (time runs left to right; the grid scale is data)."""
    x = x.copy()
    rgb = x[:3].transpose(1, 2, 0).astype(np.float32)
    b = rng.uniform(-cfg.brightness, cfg.brightness)
    c = rng.uniform(-cfg.contrast, cfg.contrast)
    mean = rgb.mean()
    rgb = (rgb - mean) * (1 + c) + mean * (1 + b)
    rgb = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    if rng.random() < cfg.blur_p:
        sigma = rng.uniform(0.1, cfg.blur_sigma_max)
        rgb = cv2.GaussianBlur(rgb, (0, 0), sigmaX=sigma, sigmaY=sigma)
    if rng.random() < cfg.jpeg_p:
        q = int(rng.integers(cfg.jpeg_quality[0], cfg.jpeg_quality[1] + 1))
        ok, buf = cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])
        rgb = cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1]
    x[:3] = rgb.transpose(2, 0, 1)
    t = cfg.translate_px
    if t:
        dy, dx = (int(v) for v in rng.integers(-t, t + 1, size=2))
        x = translate(x, dy, dx)
    return x


def translate(x: np.ndarray, dy: int, dx: int) -> np.ndarray:
    out = np.empty_like(x)
    out[:3] = RGB_FILL
    out[3:] = OVERLAY_FILL
    h, w = x.shape[1:]
    ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    out[:, yd, xd] = x[:, ys, xs]
    return out


# ------------------------------------------------------------------ the shard split
class ShardSplit:
    """One split's shards: manifest + samples table, with random access by byte offset."""

    COLUMNS = ("shard", "rgb_offset", "rgb_size", "ovl_offset", "ovl_size", "error_mv", "log_error", "error_map",
               "image_id", "region_id", "record_id", "key")

    def __init__(self, root: str | Path, split: str, verify: bool = True) -> None:
        import pyarrow.parquet as pq

        self.dir = Path(root) / split
        self.manifest: ShardManifest = load_shard_manifest(
            self.dir / "manifest.json", expect=Provenance(renderer_version=RENDERER_VERSION), verify_files=verify)
        if self.manifest.split != split:
            raise ValueError(f"{self.dir}: manifest is for split {self.manifest.split!r}, not {split!r}")
        if self.manifest.codec_version != codec.CODEC_VERSION:
            raise ValueError(f"{self.dir}: codec {self.manifest.codec_version}, this code reads {codec.CODEC_VERSION}")
        t = pq.read_table(self.dir / "samples.parquet").to_pydict() if self.manifest.n_samples else {}
        self.n = self.manifest.n_samples
        self.shard = np.asarray(t.get("shard", []), dtype=object)
        self.offsets = np.asarray([t.get(k, []) for k in ("rgb_offset", "rgb_size", "ovl_offset", "ovl_size")],
                                  dtype=np.int64).reshape(4, -1).T
        self.error_mv = np.asarray(t.get("error_mv", []), dtype=np.float64)
        self.log_error = np.asarray(t.get("log_error", []), dtype=np.float32)
        self.error_map = np.asarray(t.get("error_map", []), dtype=np.float32).reshape(self.n, -1)
        self.image_id = list(t.get("image_id", []))
        self.region_id = list(t.get("region_id", []))
        self.record_id = list(t.get("record_id", []))
        self._files: dict[str, int] = {}       # shard name -> file descriptor, owned by self._pid
        self._pid = os.getpid()

    def __getstate__(self) -> dict:            # spawned loader workers open their own files
        st = dict(self.__dict__)
        st["_files"], st["_pid"] = {}, None
        return st

    def subset(self, idx: np.ndarray) -> ShardSplit:
        """A view of the samples `idx` (same files and manifest), e.g. for an overfit check."""
        import copy

        sub = copy.copy(self)
        idx = np.asarray(idx, dtype=np.int64)
        sub.n = len(idx)
        sub.shard, sub.offsets = self.shard[idx], self.offsets[idx]
        sub.error_mv, sub.log_error, sub.error_map = self.error_mv[idx], self.log_error[idx], self.error_map[idx]
        sub.image_id = [self.image_id[i] for i in idx]
        sub.region_id = [self.region_id[i] for i in idx]
        sub.record_id = [self.record_id[i] for i in idx]
        sub._files, sub._pid = {}, os.getpid()
        return sub

    def _fd(self, name: str) -> int:
        # A forked loader worker (Linux) inherits the parent's descriptors without pickling, and
        # with them a file position shared by every process: never reuse them, open our own.
        if self._pid != os.getpid():
            self._files, self._pid = {}, os.getpid()
        fd = self._files.get(name)
        if fd is None:
            fd = self._files[name] = os.open(self.dir / name, os.O_RDONLY)
        return fd

    def read(self, i: int) -> np.ndarray:
        fd = self._fd(self.shard[i])
        ro, rs, oo, os_ = (int(v) for v in self.offsets[i])
        rgb, ovl = os.pread(fd, rs, ro), os.pread(fd, os_, oo)    # positional: no shared file offset
        if len(rgb) != rs or len(ovl) != os_:
            raise ValueError(f"{self.dir / self.shard[i]}: short read at sample {i}")
        return codec.decode(rgb, ovl)


# ------------------------------------------------------------------ sampling (section 6.6)
class EpochSampler(Sampler):
    """Yields (epoch, position, sample index) keys for one epoch of `n_samples` draws.

    Regions with error > hard_tau are drawn with total probability max(hard_share, their
    natural share); the rest share the remainder. Draws are with replacement, from a
    generator seeded by (seed, epoch), so the order is fixed by the seed alone."""

    def __init__(self, error_mv: np.ndarray, cfg: SamplingSection, n_samples: int, seed: int) -> None:
        self.n_samples, self.seed = n_samples, seed
        hard = error_mv > cfg.hard_tau_mv
        n_hard, n = int(hard.sum()), len(error_mv)
        share = max(cfg.hard_share, n_hard / n) if n_hard else 0.0
        if n_hard == n:
            share = 1.0
        w = np.where(hard, share / max(n_hard, 1), (1 - share) / max(n - n_hard, 1))
        self.p = w / w.sum()
        self.natural_hard_share = n_hard / n if n else 0.0
        self.epoch, self.start = 0, 0

    def set_epoch(self, epoch: int, start: int = 0) -> None:
        self.epoch, self.start = epoch, start

    def indices(self, epoch: int) -> np.ndarray:
        rng = np.random.default_rng([self.seed, epoch, 0x5A3])
        return rng.choice(len(self.p), size=self.n_samples, replace=True, p=self.p)

    def __iter__(self):  # type: ignore[no-untyped-def]
        idx = self.indices(self.epoch)
        for k in range(self.start, self.n_samples):
            yield (self.epoch, k, int(idx[k]))

    def __len__(self) -> int:
        return self.n_samples - self.start


class TrainDataset(Dataset):
    def __init__(self, split: ShardSplit, spec: InputSection, aug: AugmentSection, seed: int) -> None:
        self.split, self.spec, self.aug, self.seed = split, spec, aug, seed

    def __len__(self) -> int:
        return self.split.n

    def __getitem__(self, key: tuple[int, int, int]):  # type: ignore[no-untyped-def]
        epoch, k, i = key
        rng = np.random.default_rng([self.seed, epoch, k])
        x = model_input(augment(self.split.read(i), rng, self.aug), self.spec)
        return torch.from_numpy(x), self.split.log_error[i], torch.from_numpy(self.split.error_map[i])


class EvalDataset(Dataset):
    def __init__(self, split: ShardSplit, spec: InputSection) -> None:
        self.split, self.spec = split, spec

    def __len__(self) -> int:
        return self.split.n

    def __getitem__(self, i: int):  # type: ignore[no-untyped-def]
        x = model_input(self.split.read(i), self.spec)
        return torch.from_numpy(x), self.split.log_error[i], torch.from_numpy(self.split.error_map[i])
