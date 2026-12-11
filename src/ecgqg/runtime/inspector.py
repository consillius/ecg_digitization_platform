"""D4 Inspector: score every lead region of one digitized image with the bundle's ensemble
(design contract, sections 3 D4 and 5.3).

    LeadInspector(bundle, profile).inspect(result) -> RegionScores

Each region is rendered by A3, passed through the shard codec (`codec.canonical`, ADR-026) and
`model_input()` exactly as the scorer's shards were, so the model sees the pixels it was
calibrated on. All regions of an image go through each member in one batch, in the bundle's
precision. Per region: u = the members' mean scalar output, sigma = their population spread,
error_map = their position-wise mean map (log-error, like the labels). A region that fails to
render gets u = +inf, so the gate flags it.

The four rhythm tiles stay separate here; `lead_score()` combines them into one II-rhythm score
by taking the largest (one bad tile is enough to distrust the strip).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ecgqg.contracts.versions import ERROR_MAP_LEN, RHYTHM_KEY, region_signal_key


@dataclass
class RegionScore:
    u: float
    sigma: float
    error_map: list[float]            # ERROR_MAP_LEN values, log-error; empty when not rendered
    members: list[float]
    render_error: str | None = None


@dataclass
class RegionScores:
    image_id: str
    regions: dict[str, RegionScore] = field(default_factory=dict)

    def lead_score(self, key: str) -> tuple[float, list[str]]:
        """A signal key's score and the regions it came from. II-rhythm: the largest tile score."""
        ids = [r for r in self.regions if region_signal_key(r) == key]
        if not ids:
            return math.inf, []
        if key == RHYTHM_KEY:
            return max(self.regions[r].u for r in ids), ids
        return self.regions[ids[0]].u, ids


class LeadInspector:
    def __init__(self, bundle: Any, profile: Any) -> None:
        """bundle: a loaded learn.bundle.Bundle; profile: a learn.device.DeviceProfile."""
        import torch

        from ecgqg.learn.model import Inspector

        self.bundle, self.prof, self._torch = bundle, profile, torch
        self.spec = bundle.input
        self.nets = []
        for m in bundle.members:
            net = Inspector(m["config"], pretrained=False)
            net.load_state_dict(m["state"])
            self.nets.append(net.to(profile.device).eval())

    def inputs(self, result: Any) -> tuple[list[str], np.ndarray, dict[str, str]]:
        """(rendered region ids, their model inputs as one uint8 batch, render errors by region)."""
        from ecgqg.core.codec import canonical
        from ecgqg.core.renderer import render
        from ecgqg.learn.data import model_input

        ids, xs, errors = [], [], {}
        for r in result.regions:
            try:
                xs.append(model_input(canonical(render(result, r.region_id).tensor), self.spec))
                ids.append(r.region_id)
            except Exception as exc:  # noqa: BLE001 - one region failing flags that region only
                errors[r.region_id] = f"{type(exc).__name__}: {exc}"
        return ids, (np.stack(xs) if xs else np.empty((0,))), errors

    def inspect(self, result: Any) -> RegionScores:
        torch = self._torch
        ids, x, errors = self.inputs(result)
        out = RegionScores(result.image_id)
        if ids:
            xt = self.prof.to_device(torch.from_numpy(x))
            us, maps = [], []
            with torch.no_grad():
                for net in self.nets:
                    with self.prof.autocast():
                        s, mp = net(xt)
                    us.append(s.float().cpu().numpy().astype(np.float64))
                    maps.append(mp.float().cpu().numpy().astype(np.float64))
            mu, mmap = np.stack(us), np.stack(maps)              # (M, R), (M, R, 24)
            u, sigma, emap = mu.mean(axis=0), mu.std(axis=0), mmap.mean(axis=0)
            for k, rid in enumerate(ids):
                if not np.isfinite(mu[:, k]).all():
                    errors[rid] = "non-finite model output"
                    continue
                out.regions[rid] = RegionScore(float(u[k]), float(sigma[k]), [float(v) for v in emap[k]],
                                               [float(v) for v in mu[:, k]])
        for rid, msg in errors.items():
            out.regions[rid] = RegionScore(math.inf, 0.0, [], [], render_error=msg)
        assert all(len(s.error_map) in (0, ERROR_MAP_LEN) for s in out.regions.values())
        return out
