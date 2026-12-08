"""A2 Digitizer adapter: run Open-ECG-Digitizer on one image and return one
DigitizerResult, or an ImageFailure. The only module in the system that imports the
digitizer.

How the digitizer maps pixels to signals (vendored commit, src/model/lead_identifier.py),
which this adapter inverts exactly so the renderer can draw the digitizer's claims back:

* SignalExtractor turns the straightened trace-probability map into one y-pixel line
  per printed row; LeadIdentifier._merge_nonoverlapping_lines sorts them top to bottom.
* LeadIdentifier.normalize subtracts each row's nanmean (the row's baseline), scales by
  0.1 mV/mm / avg_px_per_mm, crops to the columns [first, last] where at least
  `required_valid_samples` rows are defined, and linearly resamples that span to 5000
  samples. So sample s of every row sits at column first + s * (L - 1) / 4999, L = last - first + 1.
* Each row is cut into `cols` equal chunks of 1250 samples, one per lead.

* SignalExtractor.preprocess_lines first crops the rows to the columns any row defines,
  so row column 0 is straightened column `col_offset`.

Read-only hooks (ADR-003) wrap SignalExtractor.preprocess_lines and four LeadIdentifier
methods on the instance to record their inputs and outputs; they return the original
values unchanged.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import math
import os
import signal as _signal
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ecgqg.contracts import DigitizerResult, ImageFailure, Region, canonical_straightened
from ecgqg.contracts.errors import ContractError
from ecgqg.contracts.versions import (
    FS,
    LEADS,
    N_SAMPLES,
    OTHER_LAYOUT_ID,
    RHYTHM_KEY,
    SCHEMA_VERSIONS,
    STANDARD_LAYOUT_ID,
)

DIGITIZER_COMMIT = "345f44e3f94769be6c7eef43d30ec71a887d5fca"
DIGITIZER_WEIGHTS_SHA256 = {
    "unet_weights_07072025.pt": "17fe7071ef270102631306127262fc08c250d79d4e3aeb572ab1719dd34d320b",
    "lead_name_unet_weights_07072025.pt": "840bd6bf2433ee6c22db67f57c861d9d427f29e10a32eeb334f0bcf061b175a2",
}
_ROOT = Path(__file__).resolve().parents[3]
DIGITIZER_DIR = Path(os.environ.get("ECGQG_DIGITIZER_DIR", _ROOT / "vendor" / "open_ecg_digitizer"))
WEIGHTS_DIR = Path(os.environ.get("ECGQG_DIGITIZER_WEIGHTS", _ROOT / "vendor" / "digitizer_weights"))

# The adapter's own behaviour, recorded with every cache (B3) next to the digitizer commit, so a
# cache made by an older adapter is never extended by a newer one.
#   1.0  plane A
#   1.1  an upside-down page is digitized again turned 180 degrees (ADR-032)
ADAPTER_VERSION = "1.1"

# Where the digitizer runs (ADR-033). "gpu": the whole pipeline on the device. "hybrid": the
# pipeline (float64 geometry) on the CPU, only the two U-Nets on the device. "auto": hybrid on
# MPS (no float64 there, ADR-008), gpu on CUDA, cpu on the CPU.
PLACEMENTS = ("auto", "gpu", "hybrid")

DEFAULT_TIMEOUT_S = 60.0
DIGITIZER_SEED = 42                     # the digitizer's own default per-image seed
MV_PER_MM = 0.1                         # LeadIdentifier default: 10 mm/mV
STANDARD_DIGITIZER_LAYOUT = "3x4+1R"    # name of the standard layout in the layout file
PX_PER_MM_RANGE = (2.0, 100.0)          # outside this the grid estimate is treated as missing

# The digitizer configuration, pinned with the commit (ADR-006). It is the upstream
# inference_wrapper_george-moody-2024.yml (made for ECG-Image-Database-style pages)
# with target_num_samples = 5000 (10 s at 500 Hz) and paths made absolute.
def _digitizer_config(device: str) -> dict[str, Any]:
    d = DIGITIZER_DIR
    return {
        "SIGNAL_EXTRACTOR": {"class_path": "src.model.signal_extractor.SignalExtractor", "KWARGS": {}},
        "PERSPECTIVE_DETECTOR": {"class_path": "src.model.perspective_detector.PerspectiveDetector",
                                 "KWARGS": {"num_thetas": 250}},
        "DEWARPER": {"class_path": "src.model.dewarper.Dewarper", "KWARGS": {"abs_peak_threshold": 0.1}},
        "SEGMENTATION_MODEL": {
            "class_path": "src.model.unet.UNet",
            "weight_path": str(WEIGHTS_DIR / "unet_weights_07072025.pt"),
            "KWARGS": {"num_in_channels": 3, "num_out_channels": 4,
                       "dims": [32, 64, 128, 256, 320, 320, 320, 320], "depth": 2},
        },
        "CROPPER": {"class_path": "src.model.cropper.Cropper",
                    "KWARGS": {"granularity": 80, "percentiles": [0.02, 0.98], "alpha": 0.85}},
        "PIXEL_SIZE_FINDER": {"class_path": "src.model.pixel_size_finder.PixelSizeFinder",
                              "KWARGS": {"min_number_of_grid_lines": 30, "max_number_of_grid_lines": 70,
                                         "lower_grid_line_factor": 0.5}},
        "LAYOUT_IDENTIFIER": {
            "class_path": "src.model.lead_identifier.LeadIdentifier",
            "config_path": str(d / "src/config/lead_layouts_george-moody-2024.yml"),
            "unet_config_path": str(d / "src/config/lead_name_unet.yml"),
            "unet_weight_path": str(WEIGHTS_DIR / "lead_name_unet_weights_07072025.pt"),
            "KWARGS": {"debug": False, "device": device, "possibly_flipped": True,
                       "target_num_samples": N_SAMPLES, "required_valid_samples": 2},
        },
    }


WRAPPER_KWARGS = {"resample_size": 3000, "rotate_on_resample": True, "enable_timing": False,
                  "apply_dewarping": False}


def resolve_placement(device: str, placement: str = "auto") -> str:
    kind = device.split(":")[0]
    if placement not in PLACEMENTS:
        raise ValueError(f"placement must be one of {PLACEMENTS}, not {placement!r}")
    if kind == "cpu":
        return "cpu"
    if kind == "mps":
        if placement == "gpu":
            raise ValueError("placement 'gpu' is impossible on MPS: the digitizer's geometry needs float64 (ADR-008)")
        return "hybrid"
    return "gpu" if placement == "auto" else placement


def device_class(device: str, placement: str = "auto") -> str:
    """The numerics class of a digitizer run: one per cache (ADR-008, ADR-024). Geometry on the
    CPU and geometry on the GPU give different floats, so CUDA has two classes."""
    kind = device.split(":")[0]
    return "cuda-hybrid" if kind == "cuda" and resolve_placement(device, placement) == "hybrid" else kind


# ------------------------------------------------------------------ input image
@dataclass
class InputImage:
    image_id: str                 # first 16 hex of sha256(image bytes)
    rgb: np.ndarray               # H x W x 3 uint8
    source_path: str = ""


def image_id_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def load_image(path: str | Path) -> InputImage | ImageFailure:
    """Decode an image file the way the digitizer does (RGB, alpha dropped, gray expanded)."""
    import cv2

    path = Path(path)
    try:
        data = path.read_bytes()
    except OSError as exc:
        return ImageFailure(image_id="0" * 16, reason="UNREADABLE", message=str(exc))
    iid = image_id_of(data)
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return ImageFailure(image_id=iid, reason="UNREADABLE", message=f"cannot decode {path.name}")
    return InputImage(iid, np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), str(path))


# ------------------------------------------------------------------ hooks
@dataclass
class _Trace:
    """Values recorded by the read-only hooks during one forward pass."""
    col_offset: int | None = None               # columns SignalExtractor.preprocess_lines cropped off
    merged_px: np.ndarray | None = None         # rows x W', y pixel per column, top to bottom
    row_means: np.ndarray | None = None         # per-row nanmean (baseline row)
    first: int | None = None
    last: int | None = None
    match: dict[str, Any] | None = None         # _match_layout's return, before any default
    n_detected: int = 0
    stdout: str = ""
    notes: list[str] = field(default_factory=list)


class _Timeout(Exception):
    pass


@contextlib.contextmanager
def _deadline(seconds: float | None):  # type: ignore[no-untyped-def]
    """SIGALRM deadline in the main thread; elsewhere the caller checks elapsed time."""
    use = bool(seconds) and threading.current_thread() is threading.main_thread() and hasattr(_signal, "SIGALRM")
    if not use:
        yield
        return

    def _raise(signum, frame):  # type: ignore[no-untyped-def]
        raise _Timeout()

    old = _signal.signal(_signal.SIGALRM, _raise)
    _signal.setitimer(_signal.ITIMER_REAL, float(seconds))  # type: ignore[arg-type]
    try:
        yield
    finally:
        _signal.setitimer(_signal.ITIMER_REAL, 0)
        _signal.signal(_signal.SIGALRM, old)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _vendored_commit(repo: Path) -> str:
    head = (repo / ".git" / "HEAD").read_text().strip()
    if head.startswith("ref:"):
        head = (repo / ".git" / head.split(" ", 1)[1]).read_text().strip()
    return head


# ------------------------------------------------------------------ adapter
class DigitizerAdapter:
    """Holds one loaded digitizer (weights loaded once per process)."""

    def __init__(self, device: str = "cpu", timeout_s: float | None = DEFAULT_TIMEOUT_S,
                 verify: bool = True, gpu_lock: Any = None, placement: str = "auto") -> None:
        """gpu_lock: an optional lock or semaphore shared between processes (B3, ADR-024).
        Each U-Net call holds it, so K worker processes never run the U-Nets' memory peak at
        the same time while their CPU geometry still overlaps. Placement only."""
        if verify:
            self._verify_vendor()
        self.device = device
        self.placement = resolve_placement(device, placement)
        self.device_class = device_class(device, placement)
        self.timeout_s = timeout_s
        self.commit = DIGITIZER_COMMIT
        self.last_info: dict[str, Any] = {}
        if str(DIGITIZER_DIR) not in sys.path:
            sys.path.insert(0, str(DIGITIZER_DIR))
        import torch
        from src.model.inference_wrapper import InferenceWrapper  # vendored digitizer
        from yacs.config import CfgNode

        self._torch = torch
        # Hybrid placement: the pipeline (float64 geometry) on the CPU, only the two U-Nets on the
        # device. Forced on MPS, which lacks float64 (ADR-008); a choice on CUDA (ADR-033).
        pipeline_device = "cpu" if self.placement == "hybrid" else device
        cfg = CfgNode(_digitizer_config(pipeline_device), new_allowed=True)
        with contextlib.redirect_stdout(io.StringIO()):
            self.wrapper = InferenceWrapper(config=cfg, device=pipeline_device, seed=DIGITIZER_SEED,
                                            **WRAPPER_KWARGS)
        if self.placement == "hybrid":
            self.wrapper.segmentation_model = _DeviceShim(self.wrapper.segmentation_model, device)
            self.wrapper.identifier.unet = _DeviceShim(self.wrapper.identifier.unet, device)
        if gpu_lock is not None:
            self.wrapper.segmentation_model = _Locked(self.wrapper.segmentation_model, gpu_lock, device)
            self.wrapper.identifier.unet = _Locked(self.wrapper.identifier.unet, gpu_lock, device)
        self._trace = _Trace()
        self._install_hooks()

    # -- provenance checks -------------------------------------------------
    @staticmethod
    def _verify_vendor() -> None:
        if not (DIGITIZER_DIR / ".git").exists():
            raise RuntimeError(f"digitizer not found at {DIGITIZER_DIR}; run scripts/fetch_digitizer.sh")
        found = _vendored_commit(DIGITIZER_DIR)
        if found != DIGITIZER_COMMIT:
            raise RuntimeError(f"vendored digitizer is at {found}, expected {DIGITIZER_COMMIT}")
        for name, sha in DIGITIZER_WEIGHTS_SHA256.items():
            p = WEIGHTS_DIR / name
            if not p.exists() or _sha256(p) != sha:
                raise RuntimeError(f"digitizer weights {p} missing or sha256 mismatch")

    # -- read-only hooks ---------------------------------------------------
    def _install_hooks(self) -> None:
        ident = self.wrapper.identifier
        torch = self._torch
        orig_merge = ident._merge_nonoverlapping_lines
        orig_normalize = ident.normalize
        orig_match = ident._match_layout
        orig_detect = ident.detect_leads
        extractor = self.wrapper.signal_extractor
        orig_preprocess = extractor.preprocess_lines

        def preprocess(lines):  # type: ignore[no-untyped-def]
            # preprocess_lines crops every row to the first..last column any row defines and
            # drops the offset; record it exactly as it computes it.
            tmp = lines.clone()
            tmp[tmp == 0] = float("nan")
            valid_cols = tmp.nan_to_num(0.0).abs().sum(0) > 0
            self._trace.col_offset = int(torch.nonzero(valid_cols, as_tuple=True)[0][0].item())
            return orig_preprocess(lines)

        def merge(lines):  # type: ignore[no-untyped-def]
            out = orig_merge(lines)
            self._trace.merged_px = out.detach().cpu().numpy().astype(np.float64)
            return out

        def normalize(lines, avg_pixel_per_mm, mv_per_mm):  # type: ignore[no-untyped-def]
            # Record the row baselines and the crop span exactly as normalize computes them.
            means = lines.nanmean(dim=1)
            counts = torch.sum(~torch.isnan(lines), dim=0).numpy()
            req = ident.required_valid_samples
            first = int(np.argmax(counts >= req))
            last = lines.shape[1] - int(np.argmax(counts[::-1] >= req)) - 1
            if first > last:
                first, last = 0, lines.shape[1] - 1
            self._trace.row_means = means.detach().cpu().numpy().astype(np.float64)
            self._trace.first, self._trace.last = first, last
            return orig_normalize(lines, avg_pixel_per_mm, mv_per_mm)

        def match_layout(*args, **kwargs):  # type: ignore[no-untyped-def]
            out = orig_match(*args, **kwargs)
            self._trace.match = dict(out)
            return out

        def detect(*args, **kwargs):  # type: ignore[no-untyped-def]
            out = orig_detect(*args, **kwargs)
            self._trace.n_detected = len(out)
            return out

        ident._merge_nonoverlapping_lines = merge
        ident.normalize = normalize
        ident._match_layout = match_layout
        ident.detect_leads = detect
        extractor.preprocess_lines = preprocess

    # -- public --------------------------------------------------------------
    def digitize(self, image: InputImage) -> DigitizerResult | ImageFailure:
        """One image -> one result. `last_info` then says how it went: the page orientation
        used (0 or 180 degrees), the number of digitizer passes, and the seconds taken."""
        iid = image.image_id
        self._trace = _Trace()
        self.last_info = {"orientation_deg": 0, "passes": 0}
        t_start = time.monotonic()
        try:
            with _deadline(self.timeout_s):
                out = self._forward_retrying_oom(image.rgb)
        except _Timeout:
            return ImageFailure(image_id=iid, reason="TIMEOUT", message=f"digitizer exceeded {self.timeout_s:.0f} s")
        except Exception as exc:  # noqa: BLE001 - any digitizer exception is a per-image failure
            return ImageFailure(image_id=iid, reason="DIGITIZER_ERROR", message=f"{type(exc).__name__}: {exc}")
        finally:
            _release_cache(self._torch, self.device)
        if self.timeout_s and time.monotonic() - t_start > self.timeout_s:
            return ImageFailure(image_id=iid, reason="TIMEOUT", message=f"digitizer exceeded {self.timeout_s:.0f} s")
        try:
            return self._build(iid, out)
        except _Failure as f:
            return ImageFailure(image_id=iid, reason=f.reason, message=f.message)
        except ContractError as exc:
            return ImageFailure(image_id=iid, reason="DIGITIZER_ERROR", message=f"result failed contract: {exc}")

    def _forward_retrying_oom(self, rgb: np.ndarray) -> dict[str, Any]:
        """Out of accelerator memory is a fact about the machine at that moment (other workers,
        other people's jobs on a shared GPU), not about the page: release the cache, wait, and
        digitize the page again from a clean state, inside the same time limit. Only a page that
        still finds no memory after the last wait fails, and the engine retries it on the next
        run (engine.transient_failure). A retry gives the same result: the pipeline is
        deterministic for a given device class."""
        retries = 0
        for wait in (*OOM_RETRY_WAITS_S, None):
            self._trace = _Trace()
            self.last_info = {"orientation_deg": 0, "passes": 0, **({"oom_retries": retries} if retries else {})}
            try:
                return self._forward_upright(rgb)
            except Exception as exc:
                if wait is None or not is_out_of_memory(exc):
                    raise
                _release_cache(self._torch, self.device)
                retries += 1
                time.sleep(wait)
        raise AssertionError("unreachable")

    def _forward_upright(self, rgb: np.ndarray) -> dict[str, Any]:
        """ADR-032. The digitizer may match the layout upside down, but then only flips its signal
        lines; the page geometry the renderer draws on would still be upside down. So a page
        whose best match is flipped is digitized again turned 180 degrees, where it matches
        upright and every field describes the straightened image exactly. A page that looks
        flipped both ways is digitized as before ADR-032 (flip candidates off)."""
        ident = self.wrapper.identifier
        out = self._forward(rgb)
        if not _flipped(out):
            return out
        self._trace = _Trace()
        turned = self._forward(np.ascontiguousarray(rgb[::-1, ::-1]))
        if not _flipped(turned):
            self.last_info["orientation_deg"] = 180
            return turned
        self._trace = _Trace()
        ident.possibly_flipped = False
        try:
            return self._forward(rgb)
        finally:
            ident.possibly_flipped = True

    def _forward(self, rgb: np.ndarray) -> dict[str, Any]:
        self.last_info["passes"] = self.last_info.get("passes", 0) + 1
        torch = self._torch
        tensor = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).unsqueeze(0)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), torch.no_grad():
            out = self.wrapper(tensor, layout_should_include_substring=None)
        self._trace.stdout = buf.getvalue()
        return out

    # -- result builder ------------------------------------------------------
    def _build(self, iid: str, out: dict[str, Any]) -> DigitizerResult:
        tr = self._trace
        derived: list[str] = []

        # Grid scale, straight from PixelSizeFinder (mm per pixel).
        sp = out["pixel_spacing_mm"]
        mmx, mmy, avg_ppm = float(sp["x"]), float(sp["y"]), float(sp["average_pixel_per_mm"])
        ppx, ppy = (1.0 / mmx if mmx > 0 else math.inf), (1.0 / mmy if mmy > 0 else math.inf)
        lo, hi = PX_PER_MM_RANGE
        if not all(math.isfinite(v) and lo <= v <= hi for v in (ppx, ppy, avg_ppm)):
            raise _Failure("NO_GRID", f"grid scale not found (px/mm x={ppx:.3g}, y={ppy:.3g})")

        # Layout.
        if tr.merged_px is None or tr.merged_px.shape[0] == 0 or tr.row_means is None:
            raise _Failure("NO_LAYOUT", "no trace rows extracted")
        if tr.n_detected <= 2 or not tr.match or "layout" not in tr.match:
            raise _Failure("NO_LAYOUT", f"layout not identified ({tr.n_detected} lead labels detected)")
        if str(out["signal"]["layout_is_flipped"]) == "True":
            raise _Failure("NO_LAYOUT", "layout matched only upside down")
        layout_name: str = tr.match["layout"]
        layout_def = self.wrapper.identifier.layouts[layout_name]
        lines = out["signal"]["lines"]
        if lines is None:
            raise _Failure("NO_LAYOUT", "no normalized lines")
        lines_uv = lines.detach().cpu().numpy().astype(np.float64)        # rows x 5000, µV
        n_rows = lines_uv.shape[0]
        rows_def = [r if isinstance(r, list) else [r] for r in layout_def["leads"]]
        cols = int(layout_def["layout"]["cols"])
        standard = layout_name == STANDARD_DIGITIZER_LAYOUT and n_rows >= len(rows_def) == 4
        layout_id = STANDARD_LAYOUT_ID if standard else OTHER_LAYOUT_ID

        # Straightened image and trace probability, in the digitizer's aligned frame.
        aligned = out["aligned"]["image"].squeeze(0).detach().cpu().numpy()        # 3 x H x W in [0, 1]
        rgb = np.clip(np.rint(aligned.transpose(1, 2, 0) * 255.0), 0, 255).astype(np.uint8)
        straightened, jpeg = canonical_straightened(rgb)
        h, w = straightened.shape[:2]
        tp = out["aligned"]["signal_prob"].squeeze().detach().cpu().numpy()
        trace_prob = np.clip(np.nan_to_num(tp, nan=0.0), 0.0, 1.0).astype(np.float16)
        if trace_prob.shape != (h, w):
            raise _Failure("DIGITIZER_ERROR", f"trace_prob {trace_prob.shape} != image {(h, w)}")

        # Time axis: sample s of every row is drawn at column first + s * (L - 1) / (N - 1).
        if tr.col_offset is None:
            raise _Failure("DIGITIZER_ERROR", "column offset of the trace rows was not recorded")
        first = int(tr.first) + tr.col_offset                              # type: ignore[arg-type]
        last = int(tr.last) + tr.col_offset                                # type: ignore[arg-type]
        px_per_s = FS * (last - first) / (N_SAMPLES - 1)
        mm_per_s = px_per_s / ppx
        # Voltage axis: v = -(y - baseline) * 0.1 / avg_ppm  =>  y = baseline - v * 10 * avg_ppm.
        mm_per_mv = (1.0 / MV_PER_MM) * avg_ppm / ppy
        derived += ["mm_per_s", "mm_per_mv"]

        baselines = tr.row_means
        n_lead_rows = min(n_rows, len(rows_def))
        row_y = [float(b) for b in baselines[:n_rows]]

        def row_band(r: int) -> tuple[int, int]:
            b = row_y[r]
            up = (row_y[r] - row_y[r - 1]) / 2 if r > 0 else ((row_y[r + 1] - b) / 2 if n_rows > 1 else b)
            dn = (row_y[r + 1] - b) / 2 if r + 1 < n_rows else ((b - row_y[r - 1]) / 2 if n_rows > 1 else h - b)
            y0 = int(max(0, math.floor(b - up)))
            y1 = int(min(h, math.ceil(b + dn)))
            return y0, max(y1, y0 + 1)

        signals = {k: np.full(N_SAMPLES, np.nan, dtype=np.float32) for k in (*LEADS, RHYTHM_KEY)}
        regions: list[Region] = []
        chunk = N_SAMPLES // cols
        seen: set[str] = set()
        for r in range(n_lead_rows):
            row = rows_def[r]
            is_rhythm_row = cols == 4 and r >= 3 and all(x == "II" for x in row) and RHYTHM_KEY + "#0" not in seen
            y0, y1 = row_band(r)
            for c, name in enumerate(row):
                s0 = c * chunk
                s1 = (c + 1) * chunk if c < cols - 1 else N_SAMPLES
                if is_rhythm_row:
                    rid, key, lead = f"{RHYTHM_KEY}#{c}", RHYTHM_KEY, "II"
                else:
                    lead = name.lstrip("-")
                    if lead not in LEADS or lead in seen:
                        continue
                    rid, key = lead, lead
                sign = -1.0 if name.startswith("-") else 1.0
                seen.add(rid)
                signals[key][s0:s1] = (sign * lines_uv[r, s0:s1] / 1000.0).astype(np.float32)
                t0, t1 = s0 / FS, s1 / FS
                xa = first + s0 * (last - first) / (N_SAMPLES - 1)
                xb = first + s1 * (last - first) / (N_SAMPLES - 1)
                x0 = int(max(0, math.floor(xa)))
                x1 = int(min(w, math.ceil(xb)))
                regions.append(Region(region_id=rid, lead=lead, box=(x0, y0, max(x1, x0 + 1), y1),
                                      t0=t0, t1=t1, x_at_t0=xa, baseline_row=row_y[r]))
        derived += ["regions.box", "regions.x_at_t0", "regions.baseline_row"]

        grid_origin = _grid_origin(out["aligned"]["grid_prob"].squeeze().detach().cpu().numpy(), ppx, ppy)
        derived.append("grid_origin")

        result = DigitizerResult.checked({
            "schema_version": SCHEMA_VERSIONS["digitizer_result"],
            "image_id": iid,
            "digitizer_commit": self.commit,
            "layout_id": layout_id,
            "straightened": straightened,
            "px_per_mm": (ppx, ppy),
            "mm_per_s": mm_per_s,
            "mm_per_mv": mm_per_mv,
            "grid_origin": grid_origin,
            "regions": regions,
            "trace_prob": trace_prob,
            "signals": signals,
            "fs": FS,
            "derived_fields": derived,
        })
        result._jpeg = jpeg
        return result


def _flipped(out: dict[str, Any]) -> bool:
    return str(out.get("signal", {}).get("layout_is_flipped")) == "True"


OOM_RETRY_WAITS_S: tuple[float, ...] = (2.0, 5.0, 10.0)


def is_out_of_memory(exc: BaseException | str) -> bool:
    """CUDA, MPS or CPU allocator out of memory (torch.OutOfMemoryError, or a raw CUDA error)."""
    text = exc if isinstance(exc, str) else f"{type(exc).__name__}: {exc}"
    return "OutOfMemoryError" in text or "out of memory" in text.lower()


def _release_cache(torch: Any, device: str) -> None:
    """Hand cached accelerator memory back. On MPS the caching allocator otherwise grows to most
    of unified memory and the machine swaps (measured: 23 GB held after four pages). On CUDA,
    K worker processes share one GPU, and each would keep its own U-Net peak cached (ADR-033)."""
    kind = device.split(":")[0]
    if kind == "mps":
        torch.mps.empty_cache()
    elif kind == "cuda":
        torch.cuda.empty_cache()


def _DeviceShim(model, device: str):  # type: ignore[no-untyped-def]
    """Run `model` on `device`, taking and returning CPU tensors. Placement only.

    On MPS the allocator cache is released after every call (ADR-008). Without it, the
    lead-identifier U-Net (≈ 17 GB of activations at a 2000 × 3000 straightened photo) ran
    while the segmentation U-Net's freed buffers were still cached; unified memory then
    swapped and the call took 38 s instead of under 1 s. Numerics are unchanged."""
    import torch

    class Shim(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.inner = model.to(device).eval()

        def forward(self, x):  # type: ignore[no-untyped-def]
            y = self.inner(x.to(device)).float().cpu()
            if device == "mps":
                torch.mps.empty_cache()
            return y

    return Shim().eval()


def _Locked(model, lock, device: str = "cpu"):  # type: ignore[no-untyped-def]
    """Hold `lock` for the duration of every forward call of `model`, and release the cached
    accelerator memory before letting go, so the next process finds it free. Numerics unchanged."""
    import torch

    class Locked(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.inner = model

        def forward(self, x):  # type: ignore[no-untyped-def]
            with lock:
                y = self.inner(x)
                if device.split(":")[0] == "cuda":
                    torch.cuda.synchronize()
                _release_cache(torch, device)
                return y

    return Locked().eval()


class _Failure(Exception):
    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason, self.message = reason, message


def _grid_origin(grid_prob: np.ndarray, ppx: float, ppy: float) -> tuple[float, float]:
    """Phase of the digitizer's grid (ADR-005, ADR-016), derived from its grid-probability map.

    Per axis: the 1 mm phase maximises the grid probability summed along lines spaced by the
    digitizer's pitch. Among the five 1 mm phases, the 5 mm phase is the one whose lines carry
    the most grid probability within +-1 px (5 mm lines are printed heavier, so the segmentation
    marks them wider and more surely).
    """
    gp = np.nan_to_num(grid_prob.astype(np.float64))

    def phase(profile: np.ndarray, mean_prob: np.ndarray, pitch: float) -> float:
        n = len(profile)
        xs = np.arange(n, dtype=np.float64)
        best, best_p = -np.inf, 0.0
        for p in np.arange(0.0, pitch, 0.1):
            score = np.interp(np.arange(p, n - 1, pitch), xs, profile).sum()
            if score > best:
                best, best_p = score, p
        widened = np.maximum(np.maximum(np.roll(mean_prob, 1), mean_prob), np.roll(mean_prob, -1))
        majors = []
        for j in range(5):
            pos = np.rint(np.arange(best_p + j * pitch, n - 1, 5 * pitch)).astype(int)
            pos = pos[(pos >= 1) & (pos < n - 1)]
            majors.append(widened[pos].mean() if len(pos) else -np.inf)
        return float(best_p + int(np.argmax(majors)) * pitch)

    return phase(gp.sum(axis=0), gp.mean(axis=0), ppx), phase(gp.sum(axis=1), gp.mean(axis=1), ppy)


# ------------------------------------------------------------------ module interface
_ADAPTERS: dict[str, DigitizerAdapter] = {}


def digitize(image: InputImage, device: str = "cpu", placement: str = "auto") -> DigitizerResult | ImageFailure:
    """`digitize(image, device) -> DigitizerResult | ImageFailure` (design contract A2)."""
    key = f"{device}/{resolve_placement(device, placement)}"
    if key not in _ADAPTERS:
        _ADAPTERS[key] = DigitizerAdapter(device=device, placement=placement)
    return _ADAPTERS[key].digitize(image)
