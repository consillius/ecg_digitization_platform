"""4.2 Lead input: produced by the renderer (A3), consumed by the shard writer and the inspector.

Channels: 0-2 RGB crop, 3 digitized trace redrawn (anti-aliased, 2 px, 255 = line),
4 digitizer grid redrawn (5 mm = 255, 1 mm = 96), 5 trace probability x 255.
"""

from __future__ import annotations

import math

import numpy as np
from pydantic import field_validator, model_validator

from ._base import ContractModel
from .versions import LEAD_INPUT_SHAPE, STANDARD_REGION_IDS


class LeadInput(ContractModel):
    tensor: np.ndarray                     # uint8, shape (6, 384, 768)
    region_id: str
    crop_box: tuple[int, int, int, int]    # x0, y0, x1, y1 in straightened pixels (may exceed the image)
    scale: tuple[float, float]             # crop pixels -> input pixels, (x, y)
    pad_fraction: float
    has_trace_prob: bool
    renderer_version: str

    @field_validator("tensor")
    @classmethod
    def _tensor(cls, v: np.ndarray) -> np.ndarray:
        if not isinstance(v, np.ndarray) or v.dtype != np.uint8 or v.shape != LEAD_INPUT_SHAPE:
            raise ValueError(f"must be a uint8 array of shape {LEAD_INPUT_SHAPE}")
        return v

    @field_validator("region_id")
    @classmethod
    def _rid(cls, v: str) -> str:
        if v not in STANDARD_REGION_IDS:
            raise ValueError(f"unknown region_id '{v}'")
        return v

    @field_validator("scale")
    @classmethod
    def _scale(cls, v: tuple[float, float]) -> tuple[float, float]:
        if not all(math.isfinite(s) and s > 0 for s in v):
            raise ValueError("must be finite and positive")
        return v

    @field_validator("pad_fraction")
    @classmethod
    def _pad(cls, v: float) -> float:
        if not (0.0 <= v <= 1.0):
            raise ValueError("must lie in [0, 1]")
        return v

    @model_validator(mode="after")
    def _cross(self) -> LeadInput:
        x0, y0, x1, y1 = self.crop_box
        if not (x0 < x1 and y0 < y1):
            raise ValueError(f"crop_box {self.crop_box} is empty")
        if not self.has_trace_prob and self.tensor[5].any():
            raise ValueError("channel 5 must be all zero when has_trace_prob is false")
        return self
