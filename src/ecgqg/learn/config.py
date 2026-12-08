"""Training configuration: two files, two kinds of setting (ADR-019, ADR-028).

  configs/model*.yaml        what changes results: architecture, input channels and size,
                             loss, optimiser, schedule, sampling, augmentation, data.
  configs/machine/*.yaml     what changes only speed: device, precision, micro-batch,
                             loader workers, compile, memory format, logging cadence.

Every key is validated (unknown keys are refused, so a typo cannot silently fall back to a
default). A model file may name a `base:` file and override part of it (the ablations do).
The trainer copies the fully resolved pair into the run directory. Command-line flags only
choose files, seeds and the output directory; they never change a setting (section 10).
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ecgqg.contracts.errors import ContractError
from ecgqg.contracts.versions import ERROR_MAP_LEN, LEAD_INPUT_SHAPE

ROOT = Path(__file__).resolve().parents[3]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# ------------------------------------------------------------------ model file
class ModelSection(_Strict):
    backbone: str = "convnext_tiny.fb_in22k_ft_in1k"   # any timm model with forward_features
    pretrained: bool = True
    head_hidden: int = 256
    dropout: float = 0.1
    map_len: int = ERROR_MAP_LEN

    @field_validator("map_len")
    @classmethod
    def _map(cls, v: int) -> int:
        if v != ERROR_MAP_LEN:
            raise ValueError(f"must be {ERROR_MAP_LEN}, the label map length")
        return v


class InputSection(_Strict):
    channels: list[int] = [0, 1, 2, 3, 4, 5]           # lead-input channels fed to the model
    size: tuple[int, int] = (384, 768)                  # (height, width); downsampled in the loader

    @field_validator("channels")
    @classmethod
    def _ch(cls, v: list[int]) -> list[int]:
        if not v or sorted(set(v)) != v or not all(0 <= c < LEAD_INPUT_SHAPE[0] for c in v):
            raise ValueError(f"must be a sorted, non-empty subset of 0..{LEAD_INPUT_SHAPE[0] - 1}")
        if not any(c < 3 for c in v):
            raise ValueError("at least one RGB channel is needed to copy pretrained filters")
        return v

    @field_validator("size")
    @classmethod
    def _size(cls, v: tuple[int, int]) -> tuple[int, int]:
        h, w = v
        if h % 32 or w % 32 or h > LEAD_INPUT_SHAPE[1] or w > LEAD_INPUT_SHAPE[2]:
            raise ValueError(f"must be multiples of 32, at most {LEAD_INPUT_SHAPE[1:]}")
        return v


class LossSection(_Strict):
    huber_delta: float = 0.5
    map_weight: float = 0.5


class OptimSection(_Strict):
    batch: int = 64                    # effective batch; machines split it into micro-batches
    lr_backbone: float = 2e-4
    lr_heads: float = 1e-3
    weight_decay: float = 0.05
    decay_norm_and_bias: bool = False
    warmup_steps: int = 500
    final_lr_fraction: float = 0.01
    grad_clip: float = 1.0


class ScheduleSection(_Strict):
    epoch_regions: int = 150_000
    max_epochs: int = 12
    max_hours: float = 3.0
    patience: int = 3                  # epochs without a validation Spearman gain
    # 0: off. N > 0: a capacity check, not a result: train on N fixed train regions (chosen by
    # the seed) and validate on the same N, so the loss must fall almost to zero (GPU stage 2).
    overfit_regions: int = Field(default=0, ge=0)


class SamplingSection(_Strict):
    hard_tau_mv: float = 0.1
    hard_share: float = 0.30           # target share of regions with error > hard_tau_mv


class AugmentSection(_Strict):
    brightness: float = 0.15
    contrast: float = 0.15
    blur_p: float = 0.2
    blur_sigma_max: float = 1.0
    jpeg_p: float = 0.3
    jpeg_quality: tuple[int, int] = (60, 95)
    translate_px: int = 8


class ValidationSection(_Strict):
    taus_mv: list[float] = [0.05, 0.1, 0.2]
    localisation_tau_mv: float = 0.1


class EnsembleSection(_Strict):
    members: int = 5                   # read by the scorer and packager; the trainer trains one
    seeds: list[int] = [0, 1, 2, 3, 4]


class DataSection(_Strict):
    shards: str = "data/build/shards"  # B5 output: <shards>/train, <shards>/val


class ModelConfig(_Strict):
    name: str
    model: ModelSection = ModelSection()
    input: InputSection = InputSection()
    loss: LossSection = LossSection()
    optim: OptimSection = OptimSection()
    schedule: ScheduleSection = ScheduleSection()
    sampling: SamplingSection = SamplingSection()
    augment: AugmentSection = AugmentSection()
    validation: ValidationSection = ValidationSection()
    ensemble: EnsembleSection = EnsembleSection()
    data: DataSection = DataSection()


# ------------------------------------------------------------------ machine file
class MachineConfig(_Strict):
    name: str
    device: str = "cpu"                                 # cpu | mps | cuda | cuda:N | auto
    amp_dtype: Literal["bf16", "fp16", "fp32"] = "fp32"
    micro_batch: int = 64
    eval_batch: int = 64
    channels_last: bool = False
    compile: bool = False
    tf32: bool = False
    cudnn_benchmark: bool = False
    fused_optimizer: bool = False
    loader_workers: int = 4
    loader_threads: int | None = None                   # OpenCV threads per loader worker; None: OpenCV default
    prefetch_factor: int = 2
    pin_memory: bool = False
    verify_shards: bool = True                          # hash every shard file at start
    checkpoint_every_min: float = 30.0
    log_every_steps: int = 20
    empty_cache_after_eval: bool = False

    @field_validator("device")
    @classmethod
    def _device(cls, v: str) -> str:
        base = v.split(":")[0]
        if base not in ("cpu", "mps", "cuda", "auto"):
            raise ValueError("must be cpu, mps, cuda, cuda:N or auto")
        return v


class TrainConfig(_Strict):
    """The resolved pair, as copied into a run directory."""
    model: ModelConfig
    machine: MachineConfig

    @model_validator(mode="after")
    def _check(self) -> TrainConfig:
        if self.model.optim.batch % self.micro_batch:
            raise ValueError(f"optim.batch {self.model.optim.batch} is not a multiple of machine.micro_batch "
                             f"{self.machine.micro_batch}")
        return self

    @property
    def micro_batch(self) -> int:
        """The machine's micro-batch is a memory ceiling: a batch that fits runs in one step."""
        return min(self.machine.micro_batch, self.model.optim.batch)

    @property
    def accum_steps(self) -> int:
        return self.model.optim.batch // self.micro_batch


# ------------------------------------------------------------------ loading
def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _read_yaml(path: Path, seen: tuple[Path, ...] = ()) -> dict:
    path = path.resolve()
    if path in seen:
        raise ContractError("base", f"circular base chain {[str(p) for p in seen]}", path)
    try:
        raw = yaml.safe_load(path.read_text()) or {}
    except FileNotFoundError:
        raise ContractError("<file>", "file not found", path) from None
    base = raw.pop("base", None)
    if base is None:
        return raw
    return _merge(_read_yaml((path.parent / base), (*seen, path)), raw)


def _validated(cls, data: dict, path: Path):  # type: ignore[no-untyped-def]
    from pydantic import ValidationError

    from ecgqg.contracts._base import as_contract_error

    try:
        return cls.model_validate(data)
    except ValidationError as exc:
        raise as_contract_error(exc, path) from None


def load_model_config(path: str | Path) -> ModelConfig:
    return _validated(ModelConfig, _read_yaml(Path(path)), Path(path))


def load_machine_config(path: str | Path) -> MachineConfig:
    return _validated(MachineConfig, _read_yaml(Path(path)), Path(path))


def default_machine_file() -> Path:
    """configs/machine/{cuda,mps,cpu}.yaml by what this computer has; the choice is a file."""
    import torch

    name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    return ROOT / "configs" / "machine" / f"{name}.yaml"


def load_train_config(model_path: str | Path, machine_path: str | Path | None = None) -> TrainConfig:
    machine_path = Path(machine_path) if machine_path else default_machine_file()
    return _validated(TrainConfig, {"model": load_model_config(model_path).model_dump(),
                                    "machine": load_machine_config(machine_path).model_dump()}, Path(model_path))


def dump(cfg: TrainConfig) -> str:
    return yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False)
