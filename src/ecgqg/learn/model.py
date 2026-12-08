"""The error inspector (design contract, sections 6.4 and 6.5).

A timm backbone (ConvNeXt-Tiny by default; ResNet-34 is the fallback) whose first convolution
is widened from 3 to the configured number of input channels: RGB filters are copied, every
other channel's filter is the mean of the RGB filters, so the overlays influence the output
from the first step. Two heads read the final feature map:

  scalar  global average pool -> LayerNorm -> Linear(C, 256) -> GELU -> Dropout -> Linear(256, 1)
  map     mean over height -> (resampled to 24 positions if the width is not 24) ->
          Conv1d(C, 256, 3, padding 1) -> GELU -> Conv1d(256, 1, 1)

The model takes the lead input as stored (values 0..255, any dtype) and normalises inside:
RGB channels with the backbone's ImageNet statistics, the others divided by 255. Keeping the
normalisation in the module means the scorer and the runtime cannot normalise differently.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .config import LossSection, ModelConfig


def widen_first_conv(net: nn.Module, channels: list[int]) -> nn.Conv2d:
    """Replace the first 3-input Conv2d of `net` by one taking len(channels) inputs."""
    for _, parent in net.named_modules():
        for name, child in parent.named_children():
            if isinstance(child, nn.Conv2d) and child.in_channels == 3:
                new = nn.Conv2d(len(channels), child.out_channels, child.kernel_size, child.stride, child.padding,
                                child.dilation, child.groups, child.bias is not None, child.padding_mode)
                with torch.no_grad():
                    w = child.weight
                    mean = w.mean(dim=1)
                    new.weight.copy_(torch.stack([w[:, c] if c < 3 else mean for c in channels], dim=1))
                    if child.bias is not None:
                        new.bias.copy_(child.bias)
                setattr(parent, name, new)
                return new
    raise ValueError("backbone has no 3-channel input convolution")


class Inspector(nn.Module):
    def __init__(self, cfg: ModelConfig, pretrained: bool | None = None) -> None:
        super().__init__()
        import timm

        m, ch = cfg.model, cfg.input.channels
        self.channels = list(ch)
        self.map_len = m.map_len
        self.backbone = timm.create_model(m.backbone, pretrained=m.pretrained if pretrained is None else pretrained,
                                          num_classes=0)
        widen_first_conv(self.backbone, ch)
        c = self.backbone.num_features
        self.scalar_head = nn.Sequential(nn.LayerNorm(c), nn.Linear(c, m.head_hidden), nn.GELU(),
                                         nn.Dropout(m.dropout), nn.Linear(m.head_hidden, 1))
        self.map_head = nn.Sequential(nn.Conv1d(c, m.head_hidden, 3, padding=1), nn.GELU(),
                                      nn.Conv1d(m.head_hidden, 1, 1))
        pc = getattr(self.backbone, "pretrained_cfg", {}) or {}
        rgb_mean, rgb_std = pc.get("mean", (0.485, 0.456, 0.406)), pc.get("std", (0.229, 0.224, 0.225))
        mean = [rgb_mean[c] * 255.0 if c < 3 else 0.0 for c in ch]
        std = [rgb_std[c] * 255.0 if c < 3 else 255.0 for c in ch]
        self.register_buffer("in_mean", torch.tensor(mean).view(1, -1, 1, 1), persistent=True)
        self.register_buffer("in_std", torch.tensor(std).view(1, -1, 1, 1), persistent=True)

    def head_parameters(self) -> list[nn.Parameter]:
        return [*self.scalar_head.parameters(), *self.map_head.parameters()]

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: (B, C, H, W) lead inputs in 0..255. Returns (scalar log-error (B,), map (B, 24))."""
        x = (x.float() - self.in_mean) / self.in_std
        f = self.backbone.forward_features(x)                      # B, C, h, w
        scalar = self.scalar_head(f.mean(dim=(2, 3))).squeeze(1)
        cols = f.mean(dim=2)                                       # B, C, w
        if cols.shape[-1] != self.map_len:
            cols = F.interpolate(cols, size=self.map_len, mode="linear", align_corners=False)
        return scalar, self.map_head(cols).squeeze(1)


def inspector_loss(scalar: torch.Tensor, emap: torch.Tensor, y: torch.Tensor, y_map: torch.Tensor,
                   cfg: LossSection) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """L = H(ŷ, y) + w * mean_k H(ŷ_k, y_k), Huber at delta (section 6.5). Returns (L, scalar, map)."""
    ls = F.huber_loss(scalar.float(), y, delta=cfg.huber_delta)
    lm = F.huber_loss(emap.float(), y_map, delta=cfg.huber_delta)
    return ls + cfg.map_weight * lm, ls, lm


def param_groups(model: Inspector, lr_backbone: float, lr_heads: float, weight_decay: float,
                 decay_norm_and_bias: bool) -> list[dict]:
    """Backbone and heads at their own learning rates. Unless decay_norm_and_bias, 1-D
    parameters (norm scales, biases) get no weight decay (ADR-029)."""
    head_ids = {id(p) for p in model.head_parameters()}
    groups: dict[tuple[str, bool], list[nn.Parameter]] = {}
    for p in model.parameters():
        if not p.requires_grad:
            continue
        part = "heads" if id(p) in head_ids else "backbone"
        decay = decay_norm_and_bias or p.ndim > 1
        groups.setdefault((part, decay), []).append(p)
    lr = {"backbone": lr_backbone, "heads": lr_heads}
    return [{"params": ps, "lr": lr[part], "weight_decay": weight_decay if decay else 0.0, "name": f"{part}"
             f"{'' if decay else '_nodecay'}"} for (part, decay), ps in sorted(groups.items())]
