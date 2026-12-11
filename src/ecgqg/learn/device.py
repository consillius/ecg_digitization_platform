"""Device profile: the only module that turns machine settings into torch calls (ADR-019).

Everything here reads a MachineConfig. No other learning module branches on the device: the
trainer asks this module for the device, the autocast context, the gradient scaler, the RNG
state and the cache flush, and gets the same behaviour on CPU, Apple silicon (MPS) and CUDA.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Any

import torch

from .config import MachineConfig

_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}


def resolve_device(spec: str) -> torch.device:
    if spec == "auto":
        spec = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    dev = torch.device(spec)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("machine config asks for cuda, but torch.cuda.is_available() is False")
    if dev.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("machine config asks for mps, but torch.backends.mps.is_available() is False")
    return dev


@dataclass
class DeviceProfile:
    cfg: MachineConfig
    device: torch.device

    @classmethod
    def from_config(cls, cfg: MachineConfig) -> DeviceProfile:
        prof = cls(cfg, resolve_device(cfg.device))
        if prof.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = cfg.tf32
            torch.backends.cudnn.allow_tf32 = cfg.tf32
            torch.backends.cudnn.benchmark = cfg.cudnn_benchmark
        return prof

    def deterministic(self) -> None:
        """Inference that reproduces exactly on rerun (the scorer, C2): no cuDNN autotuning, which may
        pick different kernels per run, and cuDNN's deterministic kernels only."""
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True

    # -- identity ----------------------------------------------------------
    @property
    def device_class(self) -> str:
        return self.device.type

    def describe(self) -> dict[str, Any]:
        d: dict[str, Any] = {"device": str(self.device), "device_class": self.device_class,
                             "amp_dtype": self.cfg.amp_dtype, "torch": str(torch.__version__)}
        if self.device.type == "cuda":
            d["gpu"] = torch.cuda.get_device_name(self.device)
        return d

    # -- precision -----------------------------------------------------------
    @property
    def amp_dtype(self) -> torch.dtype | None:
        return _DTYPES[self.cfg.amp_dtype]

    def autocast(self) -> contextlib.AbstractContextManager:
        if self.amp_dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(device_type=self.device.type, dtype=self.amp_dtype)

    def grad_scaler(self) -> torch.amp.GradScaler:
        """Loss scaling is needed only for fp16; for bf16 and fp32 the scaler is a no-op."""
        return torch.amp.GradScaler(self.device.type, enabled=self.cfg.amp_dtype == "fp16")

    # -- memory and transfer ---------------------------------------------------
    @property
    def memory_format(self) -> torch.memory_format:
        return torch.channels_last if self.cfg.channels_last else torch.contiguous_format

    def to_device(self, t: torch.Tensor) -> torch.Tensor:
        return t.to(self.device, non_blocking=self.cfg.pin_memory)

    def synchronize(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            torch.mps.synchronize()

    def empty_cache(self) -> None:
        if not self.cfg.empty_cache_after_eval:
            return
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        elif self.device.type == "mps":
            torch.mps.empty_cache()

    def release_memory(self) -> None:
        """Return cached accelerator memory now, whatever empty_cache_after_eval says (benchmarks)."""
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        elif self.device.type == "mps":
            torch.mps.empty_cache()

    def reset_peak_memory(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    def peak_memory_gb(self) -> float | None:
        if self.device.type == "cuda":
            return torch.cuda.max_memory_allocated(self.device) / 1e9
        if self.device.type == "mps":
            return torch.mps.driver_allocated_memory() / 1e9
        return None

    # -- random state (so a resumed run continues the same dropout stream) ------
    def rng_state(self) -> dict[str, Any]:
        st: dict[str, Any] = {"cpu": torch.get_rng_state()}
        if self.device.type == "cuda":
            st["cuda"] = torch.cuda.get_rng_state(self.device)
        elif self.device.type == "mps":
            st["mps"] = torch.mps.get_rng_state()
        return st

    def set_rng_state(self, st: dict[str, Any]) -> None:
        torch.set_rng_state(st["cpu"])
        if self.device.type == "cuda" and "cuda" in st:
            torch.cuda.set_rng_state(st["cuda"], self.device)
        elif self.device.type == "mps" and "mps" in st:
            torch.mps.set_rng_state(st["mps"])

    def seed(self, seed: int) -> None:
        torch.manual_seed(seed)          # seeds CPU, CUDA and MPS generators

    # -- optional compile ----------------------------------------------------------
    def maybe_compile(self, model: torch.nn.Module) -> torch.nn.Module:
        return torch.compile(model) if self.cfg.compile else model  # type: ignore[return-value]
