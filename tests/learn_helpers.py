"""Small configs for the C1 tests: a 3.4 M-parameter backbone at 64 x 128 on the CPU."""

from __future__ import annotations

from typing import Any

from ecgqg.learn.config import ROOT, TrainConfig, _merge, _read_yaml


def tiny_config(model: dict[str, Any] | None = None, machine: dict[str, Any] | None = None) -> TrainConfig:
    m = _merge(_read_yaml(ROOT / "configs" / "smoke.yaml"), {
        "input": {"size": [64, 128]},
        "optim": {"batch": 8, "warmup_steps": 2},
        "schedule": {"epoch_regions": 32, "max_epochs": 2, "patience": 3}})
    m = _merge(m, model or {})
    mc = _merge(_read_yaml(ROOT / "configs" / "machine" / "cpu.yaml"), {
        "micro_batch": 4, "eval_batch": 8, "loader_workers": 0, "log_every_steps": 1})
    mc = _merge(mc, machine or {})
    return TrainConfig.model_validate({"model": m, "machine": mc})
