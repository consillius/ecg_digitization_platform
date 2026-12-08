"""A3 Overlay renderer: turn one lead region of a DigitizerResult into the model's
LeadInput (design contract, sections 3 A3, 4.2 and 6.3).

A pure function: identical input gives byte-identical output (golden-file tests). The
build plane and the runtime plane both call it, so training and live inputs cannot drift.

Crop: the region box widened by 2 % of its width on each side and heightened by 50 % of
its height above and below, padded with white where it leaves the image, resized to
384 x 768. Overlays are drawn directly at input resolution so line widths are exact:

  ch 0-2  RGB crop (exact area resize, see _area_resize)
  ch 3    the digitized signal of this region redrawn with the result's own grid scale
          and baseline (x = x_at_t0 + (t - t0) * mm_per_s * px_per_mm[0],
          y = baseline_row - v * mm_per_mv * px_per_mm[1]); anti-aliased, 2 px, 255 = line
  ch 4    the digitizer's grid: lines at grid_origin + k mm; 5 mm lines 255, 1 mm lines 96
  ch 5    trace probability x 255 (all zero when the result has none), exact area resize

Every step is exact integer or IEEE arithmetic, so the output is byte-identical on every
CPU (ADR-035). Renderer 1.0 resized with OpenCV's INTER_AREA, which accumulates in float32
in an order that differs between ARM NEON and x86 AVX: one golden pixel differed by 1 level
between the Mac and the RTX machine.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import cv2
import numpy as np

from ecgqg.contracts import DigitizerResult, LeadInput
from ecgqg.contracts.versions import region_signal_key

RENDERER_VERSION = "1.1"
_SHIFT = 4                      # cv2 fixed-point sub-pixel bits
_SUB = 1 << _SHIFT
_CLIP = 30000                   # keep coordinates well inside int32 after the shift


@dataclass(frozen=True)
class RenderSpec:
    out_h: int = 384
    out_w: int = 768
    widen: float = 0.02         # of box width, each side
    heighten: float = 0.5       # of box height, above and below
    trace_px: int = 2
    major_value: int = 255
    minor_value: int = 96
    version: str = RENDERER_VERSION


DEFAULT_SPEC = RenderSpec()


def crop_box_for(box: tuple[int, int, int, int], spec: RenderSpec = DEFAULT_SPEC) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    return (int(math.floor(x0 - spec.widen * bw)), int(math.floor(y0 - spec.heighten * bh)),
            int(math.ceil(x1 + spec.widen * bw)), int(math.ceil(y1 + spec.heighten * bh)))


def _padded_crop(img: np.ndarray, box: tuple[int, int, int, int], fill: float | int) -> tuple[np.ndarray, float]:
    """Crop `box` from `img`, filling outside pixels with `fill`; returns (crop, pad fraction)."""
    x0, y0, x1, y1 = box
    h, w = img.shape[:2]
    out = np.full((y1 - y0, x1 - x0) + img.shape[2:], fill, dtype=img.dtype)
    ix0, iy0, ix1, iy1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    inside = 0
    if ix0 < ix1 and iy0 < iy1:
        out[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0] = img[iy0:iy1, ix0:ix1]
        inside = (ix1 - ix0) * (iy1 - iy0)
    return out, 1.0 - inside / float((x1 - x0) * (y1 - y0))


@functools.lru_cache(maxsize=64)
def _area_weights(n_in: int, n_out: int):  # type: ignore[no-untyped-def]
    """(n_out, n_in) integer overlaps between output and input pixels, in units where input
    pixel j spans [j * n_out, (j + 1) * n_out] and output pixel i spans [i * n_in, (i + 1) * n_in].
    Each row sums to n_in and has only the 1-3 input pixels it overlaps: a sparse matrix (CSR),
    float64 entries, exact (every entry is <= max(n_in, n_out))."""
    import scipy.sparse as sp

    i = np.arange(n_out, dtype=np.int64)
    j0 = (i * n_in) // n_out                                   # first input pixel overlapped
    j1 = np.minimum(((i + 1) * n_in - 1) // n_out, n_in - 1)   # last input pixel overlapped
    rows, cols = [], []
    for k in range(int((j1 - j0).max()) + 1):
        m = j0 + k <= j1
        rows.append(i[m])
        cols.append(j0[m] + k)
    r, c = np.concatenate(rows), np.concatenate(cols)
    w = np.minimum((r + 1) * n_in, (c + 1) * n_out) - np.maximum(r * n_in, c * n_out)
    keep = w > 0
    return sp.csr_matrix((w[keep].astype(np.float64), (r[keep], c[keep])), shape=(n_out, n_in))


def _area_resize(img: np.ndarray, out_w: int, out_h: int, vmax: int) -> np.ndarray:
    """Area-average resize of an integer image with values in [0, vmax] to uint8 in [0, 255],
    rounding half up. Exact on every platform: every product and partial sum is an integer below
    2**53, which float64 represents exactly whatever the order of addition, and the final
    rounding is integer division. Sparse products: no BLAS, so no thread pool per process."""
    h, w = img.shape[:2]
    if h * w * vmax >= 2 ** 52:
        raise ValueError(f"crop {w} x {h} too large for an exact area resize")
    wy, wx = _area_weights(h, out_h), _area_weights(w, out_w)
    c = 1 if img.ndim == 2 else img.shape[2]
    a = img.reshape(h, w * c).astype(np.float64)
    rows = np.asarray(wy @ a).reshape(out_h, w, c)                       # (out_h, w, c)
    cols = wx @ rows.transpose(1, 0, 2).reshape(w, out_h * c)            # (out_w, out_h * c)
    s = np.asarray(cols).reshape(out_w, out_h, c).transpose(1, 0, 2).astype(np.int64)
    d = h * w * vmax                                                     # out = round(255 * s / d)
    out = ((510 * s + d) // (2 * d)).astype(np.uint8)
    return out[..., 0] if img.ndim == 2 else out


def _to_fixed(v: np.ndarray) -> np.ndarray:
    return np.rint(np.clip(v, -_CLIP, _CLIP) * _SUB).astype(np.int32)


def _draw_trace(canvas: np.ndarray, xs: np.ndarray, ys: np.ndarray, thickness: int) -> None:
    """Polyline through finite points; NaN samples break the line."""
    ok = np.isfinite(xs) & np.isfinite(ys)
    if not ok.any():
        return
    idx = np.flatnonzero(ok)
    breaks = np.flatnonzero(np.diff(idx) > 1) + 1
    runs = np.split(idx, breaks)
    polys = []
    singles = []
    for run in runs:
        pts = np.stack([_to_fixed(xs[run]), _to_fixed(ys[run])], axis=1)
        (polys if len(run) > 1 else singles).append(pts)
    if polys:
        cv2.polylines(canvas, [p.reshape(-1, 1, 2) for p in polys], False, 255, thickness, cv2.LINE_AA, _SHIFT)
    for p in singles:
        cv2.circle(canvas, (int(p[0, 0]), int(p[0, 1])), (thickness * _SUB) // 2, 255, -1, cv2.LINE_AA, _SHIFT)


def _draw_grid(canvas: np.ndarray, origin: float, pitch: float, lo: float, scale: float, axis: int,
               spec: RenderSpec) -> None:
    """Lines at origin + k * pitch (straightened px) that fall inside the crop starting at `lo`."""
    n_out = canvas.shape[1] if axis == 0 else canvas.shape[0]
    hi = lo + n_out / scale
    k0 = int(math.ceil((lo - origin) / pitch))
    k1 = int(math.floor((hi - origin) / pitch))
    for value, major in ((spec.minor_value, False), (spec.major_value, True)):
        for k in range(k0, k1 + 1):
            if (k % 5 == 0) != major:
                continue
            pos = int(round((origin + k * pitch - lo) * scale))
            if 0 <= pos < n_out:
                # crossings keep the larger value, so a 5 mm line is never cut by a 1 mm one
                if axis == 0:
                    np.maximum(canvas[:, pos], value, out=canvas[:, pos])
                else:
                    np.maximum(canvas[pos, :], value, out=canvas[pos, :])


def render(result: DigitizerResult, region_id: str, spec: RenderSpec = DEFAULT_SPEC) -> LeadInput:
    """`render(result, region_id, spec) -> LeadInput` (design contract A3)."""
    region = result.region(region_id)
    cbox = crop_box_for(region.box, spec)
    cx0, cy0, cx1, cy1 = cbox
    cw, ch = cx1 - cx0, cy1 - cy0
    sx, sy = spec.out_w / cw, spec.out_h / ch

    rgb, pad = _padded_crop(result.straightened, cbox, 255)
    rgb = _area_resize(rgb, spec.out_w, spec.out_h, 255)

    # Channel 3: the region's digitized signal, drawn back through the result's mapping.
    trace = np.zeros((spec.out_h, spec.out_w), np.uint8)
    sig = result.signals[region_signal_key(region_id)]
    sl = region.sample_slice(result.fs)
    v = sig[sl].astype(np.float64)
    t = np.arange(sl.start, sl.stop, dtype=np.float64) / result.fs
    xs = region.x_at_t0 + (t - region.t0) * result.mm_per_s * result.px_per_mm[0]
    ys = region.baseline_row - v * result.mm_per_mv * result.px_per_mm[1]
    _draw_trace(trace, (xs - cx0) * sx, (ys - cy0) * sy, spec.trace_px)

    # Channel 4: the digitizer's grid.
    grid = np.zeros((spec.out_h, spec.out_w), np.uint8)
    gx, gy = result.grid_origin
    _draw_grid(grid, gx, result.px_per_mm[0], cx0, sx, axis=0, spec=spec)
    _draw_grid(grid, gy, result.px_per_mm[1], cy0, sy, axis=1, spec=spec)

    # Channel 5: trace probability.
    if result.trace_prob is not None:
        tp, _ = _padded_crop(result.trace_prob.astype(np.float32), cbox, 0.0)
        tp = np.clip(np.nan_to_num(tp, nan=0.0), 0.0, 1.0)
        q = np.rint(tp * np.float32(65535)).astype(np.int64)       # one IEEE multiply: same on every CPU
        prob = _area_resize(q, spec.out_w, spec.out_h, 65535)
    else:
        prob = np.zeros((spec.out_h, spec.out_w), np.uint8)

    tensor = np.ascontiguousarray(np.concatenate([rgb.transpose(2, 0, 1), trace[None], grid[None], prob[None]]))
    return LeadInput(tensor=tensor, region_id=region_id, crop_box=cbox, scale=(sx, sy), pad_fraction=float(pad),
                     has_trace_prob=result.trace_prob is not None, renderer_version=spec.version)


def render_all(result: DigitizerResult, spec: RenderSpec = DEFAULT_SPEC) -> list[LeadInput]:
    return [render(result, r.region_id, spec) for r in result.regions]
