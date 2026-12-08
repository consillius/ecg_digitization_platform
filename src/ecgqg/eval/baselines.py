"""E1 Baseline scorer (design contract E1, section 6.11): difficulty scores for the two baselines
in the scorer's prediction format, so the calibrator and the evaluator treat the baselines and
the learned inspector identically.

    ecgqg baselines --labels labels.parquet --cache cache --out predictions [--splits val,calib,test]

Every labelled region (label_status "ok", the regions the shards hold) is rendered once with the
renderer, and its features are stored in <out>/baseline_features.parquet; a rerun reuses them
while the label table, the renderer and this file (by its hash) are unchanged.

Baseline 1, a feature model on digitizer internals, computed on the region's lead input:
  b1_entropy  mean binary entropy of the trace probability along the redrawn trace
  b1_gap      share of trace columns whose strongest trace probability within 1 mm of the trace is
              under half the region's median column strength (the channel is area-averaged)
  b1_jump_mm  largest column-to-column jump of the digitized trace, in mm
  b1_pad      pad fraction of the crop
  The adapter exposes no grid-fit residual, so that optional feature is absent. A LightGBM
  regressor with fixed settings is trained on the train split to predict log-error; u is its
  prediction.

Baseline 2, render and compare, no learning: ink pixels are the dark pixels of the crop left
after suppressing the grid (reddish pixels, then long straight runs), kept within 3 mm of the
redrawn trace's vertical extent in each column so the neighbouring leads in the crop do not
count; u = log(share of those ink pixels farther than 2 px from the redrawn trace + share of
redrawn trace pixels farther than 2 px from any ink + 1e-3).

Writes <out>/<split>_baseline1.parquet and <out>/<split>_baseline2.parquet (PredictionRow, sigma 0,
no error map, members = [u]) and <out>/baselines_report.json (Spearman and AUROC per split, with
the same functions the trainer uses for validation).
"""

from __future__ import annotations

import math
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

BASELINES_VERSION = "1.1"
FEATURES = ("b1_entropy", "b1_gap", "b1_jump_mm", "b1_pad")
B2_EPS = 1e-3
B2_FAR_PX = 2.0
LGBM_ROUNDS = 400
LGBM_PARAMS = {"objective": "regression", "learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 50,
               "bagging_fraction": 0.8, "bagging_freq": 1, "feature_fraction": 1.0, "seed": 0,
               "deterministic": True, "force_row_wise": True, "verbose": -1}


# ------------------------------------------------------------------ features of one region
def max_jump_mm(result: Any, region_id: str) -> float:
    """Largest vertical step of the digitized trace between neighbouring pixel columns, in mm."""
    from ecgqg.contracts.versions import region_signal_key

    region = result.region(region_id)
    sl = region.sample_slice(result.fs)
    v = np.asarray(result.signals[region_signal_key(region_id)][sl], np.float64)
    t = np.arange(sl.start, sl.stop, dtype=np.float64) / result.fs
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return math.nan
    xs = region.x_at_t0 + (t[ok] - region.t0) * result.mm_per_s * result.px_per_mm[0]
    y_mm = v[ok] * result.mm_per_mv
    cols = np.arange(math.ceil(xs.min()), math.floor(xs.max()) + 1, dtype=np.float64)
    if len(cols) < 2:
        return math.nan
    return float(np.abs(np.diff(np.interp(cols, xs, y_mm))).max())


def _mm_rows(result: Any, li: Any) -> float:
    """One mm in lead-input rows."""
    return float(result.px_per_mm[1] * li.scale[1])


def baseline1_features(result: Any, li: Any) -> dict[str, float]:
    t = li.tensor
    trace = t[3] >= 128
    ent = gap = math.nan
    if li.has_trace_prob and trace.any():
        prob = t[5].astype(np.float32) / 255.0
        p = np.clip(prob[trace], 1e-6, 1 - 1e-6)
        ent = float(np.mean(-(p * np.log(p) + (1 - p) * np.log(1 - p))))
        # The probability channel is area-averaged to input resolution, so a sharp 1-pixel trace
        # arrives at a fraction of its peak: a column is a gap when the strongest probability
        # within 1 mm of the redrawn trace is under half the region's typical column strength.
        k = max(1, int(round(_mm_rows(result, li))))
        near = cv2.dilate(trace.astype(np.uint8), np.ones((2 * k + 1, 1), np.uint8)) > 0
        cols = trace.any(axis=0)
        strength = np.where(near, prob, 0.0).max(axis=0)[cols]
        ref = float(np.median(strength))
        gap = float(np.mean(strength < 0.5 * ref)) if ref > 0 else 1.0
    return {"b1_entropy": ent, "b1_gap": gap, "b1_jump_mm": max_jump_mm(result, li.region_id),
            "b1_pad": float(li.pad_fraction)}


def ink_mask(rgb: np.ndarray) -> np.ndarray:
    """Dark pixels left after suppressing the grid. rgb: H x W x 3 uint8.

    The grid is suppressed twice, without using the digitizer's own grid fit (baseline 2 judges
    the digitizer and must not borrow its answer): reddish pixels go, then any long straight run
    left (a third of the crop's width or height; dark grids of photographed and photocopied
    pages are not red), which an ECG trace never draws."""
    c = rgb.astype(np.int16)
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    red = (r - np.maximum(g, b)) > 40                                      # grid lines and their tint
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    bg = float(np.median(gray))
    ink = ~red & (gray < bg - max(40.0, 0.25 * bg))
    marks = (ink | red).astype(np.uint8)        # dark lines are crossed by red ones: search both
    h, w = ink.shape
    lines = cv2.morphologyEx(marks, cv2.MORPH_OPEN, np.ones((1, max(3, w // 3)), np.uint8)) | \
        cv2.morphologyEx(marks, cv2.MORPH_OPEN, np.ones((max(3, h // 3), 1), np.uint8))
    lines = cv2.dilate(lines, np.ones((3, 3), np.uint8))
    return ink & (lines == 0)


def _own_band(trace: np.ndarray, half_rows: float) -> np.ndarray:
    """Pixels within half_rows of the redrawn trace's vertical extent in their column, over the
    trace's horizontal span (columns the trace skips take their neighbours' extent): where this
    lead's ink can be, leaving out the neighbouring leads the crop also shows."""
    h, w = trace.shape
    cols = np.flatnonzero(trace.any(axis=0))
    band = np.zeros_like(trace)
    if not len(cols):
        return band
    rows = np.arange(h)[:, None]
    top = np.where(trace, rows, h).min(axis=0)[cols].astype(np.float64)
    bot = np.where(trace, rows, -1).max(axis=0)[cols].astype(np.float64)
    span = np.arange(cols[0], cols[-1] + 1)
    top_i, bot_i = np.interp(span, cols, top) - half_rows, np.interp(span, cols, bot) + half_rows
    band[:, span] = (rows >= top_i[None, :]) & (rows <= bot_i[None, :])
    return band


def baseline2_score(result: Any, li: Any) -> float:
    t = li.tensor
    trace = t[3] >= 128
    if not trace.any():
        return math.inf                         # nothing drawn: the worst possible agreement
    ink = ink_mask(np.ascontiguousarray(t[:3].transpose(1, 2, 0))) & _own_band(trace, 3 * _mm_rows(result, li))
    if not ink.any():
        return math.log(2.0 + B2_EPS)           # no ink at all: every trace pixel is unsupported
    d_to_trace = cv2.distanceTransform((~trace).astype(np.uint8), cv2.DIST_L2, 3)
    d_to_ink = cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, 3)
    stray_ink = float(np.mean(d_to_trace[ink] > B2_FAR_PX))
    unsupported = float(np.mean(d_to_ink[trace] > B2_FAR_PX))
    return math.log(stray_ink + unsupported + B2_EPS)


def _image_features(job: tuple[str, str, list[tuple[str, str, str, float]]]) -> list[dict[str, Any]]:
    """All labelled regions of one cached image: render each, compute both baselines' inputs."""
    from ecgqg.contracts import load_digitizer_result
    from ecgqg.core.renderer import render

    cache_dir, image_id, regions = job
    result = load_digitizer_result(Path(cache_dir) / image_id)
    out = []
    for region_id, split, record_id, log_error in regions:
        li = render(result, region_id)
        out.append({"image_id": image_id, "region_id": region_id, "split": split, "record_id": record_id,
                    "log_error": log_error, **baseline1_features(result, li), "b2_u": baseline2_score(result, li)})
    return out


# ------------------------------------------------------------------ the service
def compute_features(labels_path: str | Path, cache: str | Path, out: str | Path, workers: int = 4,
                     force: bool = False, log: Any = None) -> Any:
    """Features of every labelled region -> <out>/baseline_features.parquet (reused when fresh)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from ecgqg.build.common import ServiceLog, is_fresh, sha256_file, write_stamp
    from ecgqg.contracts import load_labels
    from ecgqg.core.renderer import RENDERER_VERSION

    log = log or ServiceLog("baselines")
    path = Path(out) / "baseline_features.parquet"
    inputs = {"labels_sha256": sha256_file(labels_path), "renderer_version": RENDERER_VERSION,
              "baselines_version": BASELINES_VERSION, "baselines_code_sha256": sha256_file(__file__),
              "cache": str(Path(cache).resolve())}
    if not force and is_fresh(path, inputs):
        log.info(f"{path} is up to date")
        return pq.read_table(path)
    by_image: dict[str, list] = defaultdict(list)
    for r in load_labels(labels_path):
        if r.label_status == "ok":
            by_image[r.image_id].append((r.region_id, r.split, r.record_id, float(r.log_error)))
    jobs = [(str(cache), iid, regs) for iid, regs in sorted(by_image.items())]
    n_regions = sum(len(j[2]) for j in jobs)
    log.info(f"features of {n_regions} labelled regions from {len(jobs)} images with {workers} workers")
    rows: list[dict[str, Any]] = []
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            for k, part in enumerate(ex.map(_image_features, jobs, chunksize=4)):
                rows += part
                if (k + 1) % 500 == 0:
                    log.info(f"{k + 1}/{len(jobs)} images, {len(rows)} regions")
    else:
        for job in jobs:
            rows += _image_features(job)
    Path(out).mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, path)
    write_stamp(path, inputs)
    log.info(f"{len(rows)} regions -> {path}")
    return table


def fit_baseline1(train: dict[str, np.ndarray], workers: int = 4) -> Any:
    """LightGBM's own API (its scikit-learn wrapper would need scikit-learn). Deterministic for a
    given thread count; the returned booster's predict() takes the FEATURES columns in order."""
    import lightgbm as lgb

    x = np.stack([train[f] for f in FEATURES], axis=1)
    data = lgb.Dataset(x, label=train["log_error"], feature_name=list(FEATURES), free_raw_data=True)
    return lgb.train({**LGBM_PARAMS, "num_threads": workers}, data, num_boost_round=LGBM_ROUNDS)


def run(labels_path: str | Path, cache: str | Path, out: str | Path, splits: tuple[str, ...] = ("val", "calib", "test"),
        workers: int = 4, force: bool = False) -> int:
    import json

    from scipy.stats import spearmanr

    from ecgqg.build.common import ServiceLog, provenance, write_json
    from ecgqg.contracts import PredictionRow, read_provenance, save_predictions
    from ecgqg.contracts.tables import LABEL_FLOOR_MV
    from ecgqg.core.renderer import RENDERER_VERSION
    from ecgqg.learn.metrics import auroc  # the trainer's own definitions (C1 validation)

    log = ServiceLog("baselines")
    out = Path(out)
    table = compute_features(labels_path, cache, out, workers, force, log)
    cols = {k: np.asarray(v) for k, v in table.to_pydict().items()}
    split_col = cols["split"]
    labels_prov = read_provenance(labels_path)

    train = {k: v[split_col == "train"] for k, v in cols.items()}
    b1, b1_problem = None, None
    if not len(train["log_error"]):
        b1_problem = "no train regions"
    else:
        try:
            b1 = fit_baseline1({k: train[k].astype(np.float64) for k in (*FEATURES, "log_error")}, workers)
            log.info(f"baseline 1: LightGBM on {len(train['log_error'])} train regions")
        except (ImportError, OSError) as exc:      # LightGBM, or its OpenMP runtime, is missing
            b1_problem = f"LightGBM unavailable: {type(exc).__name__}: {str(exc)[:200]}"
    if b1_problem:
        log.info(f"ERROR: baseline 1 is not written ({b1_problem})")

    report: dict[str, Any] = {"baselines_version": BASELINES_VERSION, "lgbm": {**LGBM_PARAMS, "rounds": LGBM_ROUNDS},
                              "baseline1_problem": b1_problem, "splits": {}}
    for split in splits:
        m = split_col == split
        if not m.any():
            log.info(f"{split}: no labelled regions")
            continue
        y = cols["log_error"][m].astype(np.float64)
        scores = {"baseline2": cols["b2_u"][m].astype(np.float64)}
        if b1 is not None:
            x = np.stack([cols[f][m].astype(np.float64) for f in FEATURES], axis=1)
            scores["baseline1"] = b1.predict(x).astype(np.float64)
        report["splits"][split] = {}
        for name, u in scores.items():
            rows = [PredictionRow(image_id=str(i), region_id=str(r), split=split, model_id=name, u=float(s),
                                  sigma=0.0, error_map_pred=[], members=[float(s)])
                    for i, r, s in zip(cols["image_id"][m], cols["region_id"][m], u, strict=True)]
            save_predictions(rows, out / f"{split}_{name}.parquet",
                             provenance(split_hash=labels_prov.split_hash, renderer_version=RENDERER_VERSION,
                                        digitizer_commit=labels_prov.digitizer_commit))
            finite = np.isfinite(u)
            err = np.exp(y) - LABEL_FLOOR_MV
            stats = {"n": int(m.sum()), "non_finite_u": int((~finite).sum()),
                     "spearman": float(spearmanr(np.where(finite, u, np.nanmax(u[finite]) + 1), y).statistic),
                     **{f"auroc@{t}": auroc(np.where(finite, u, np.inf), err > t) for t in (0.05, 0.1, 0.2)}}
            report["splits"][split][name] = stats
            log.info(f"{split} {name}: Spearman {stats['spearman']:.4f}, AUROC@0.1 {stats['auroc@0.1']:.3f} "
                     f"({stats['n']} regions)")
    write_json(out / "baselines_report.json", report)
    log.info(f"-> {out}/baselines_report.json")
    print(json.dumps(report["splits"], indent=1))
    return 1 if b1_problem else 0
