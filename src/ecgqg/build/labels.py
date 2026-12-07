"""B4 Label builder: the training targets of every lead region (design contract, section 6.2).

    ecgqg labels --cache <dir> --index index.parquet --splits splits.json --out labels.parquet [--workers N]

For a region with window [t0, t1) (lead algebra A4), digitized signal x̂ and true signal x,
both at 500 Hz in mV:

    e = min over |δ| <= 20 samples and c of  sqrt( mean over T_δ of (x̂_t - x_{t+δ} - c)^2 )

T_δ is the set of window samples t whose shifted truth sample t + δ exists. For each δ the
best c is the mean difference. Target y = log(e + 0.01); the 24-slice map applies the same
formula to each 1/24 of the window with the region's best δ and c.

Gaps (ADR-025). A window sample the digitizer left NaN is scored as 0 mV, the baseline, so a
gap costs what drawing a flat line there would cost. The contract requires gaps to remain in
e; skipping NaN samples would hide them, and an all-NaN lead would have no label at all.

Diagnostics, never targets: best shift (ms), the offset c (mV), and the gain g of the least-
squares fit x̂ ≈ g·x + o at the best shift. label_diagnostics.parquet adds the gap fraction,
the flat-line error, Pearson r and the record's limb-relation deviation (ADR-018 item 4).

Every region of every digitized image gets a row. Regions that cannot be labelled get
label_status = unlabelable and a reason: image_failed:<REASON> (the digitizer returned an
ImageFailure; 16 rows), non_standard_layout, window_mismatch, too_few_pairs.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from ecgqg.contracts import (
    LabelDiagRow,
    LabelRow,
    load_digitizer_result,
    load_image_failure,
    load_index,
    load_splits,
    save_label_diag,
    save_labels,
)
from ecgqg.contracts._base import write_json
from ecgqg.contracts.tables import LABEL_FLOOR_MV
from ecgqg.contracts.versions import ERROR_MAP_LEN, FS, STANDARD_LAYOUT_ID, STANDARD_REGION_IDS, region_lead
from ecgqg.core.lead_algebra import window_slice

from .common import ServiceLog, is_fresh, provenance, sha256_file, sha256_json, write_stamp
from .dataset import load_truth

MAX_SHIFT = 20                                    # samples = 40 ms at 500 Hz
# Shifts in order of |δ|, so a tie goes to the smaller shift and the choice is deterministic.
SHIFTS = np.array(sorted(range(-MAX_SHIFT, MAX_SHIFT + 1), key=lambda d: (abs(d), d)))
MIN_PAIR_FRACTION = 0.5                           # a shift must compare at least half the window
TAUS_MV = (0.05, 0.1, 0.2)
REGION_ORDER = {rid: i for i, rid in enumerate(STANDARD_REGION_IDS)}


# ------------------------------------------------------------------ the error (section 6.2)
def region_error(xhat: np.ndarray, x: np.ndarray, s0: int, s1: int) -> dict[str, Any] | None:
    """Label one region. xhat: the digitizer's full-length signal (NaN = no value); x: the full
    true signal; [s0, s1): the window in samples. None when no shift compares enough samples."""
    n = s1 - s0
    xh_raw = np.asarray(xhat[s0:s1], dtype=np.float64)
    gap = ~np.isfinite(xh_raw)
    xh = np.where(gap, 0.0, xh_raw)                                   # ADR-025: a gap scores as 0 mV
    idx = np.arange(s0, s1)[None, :] + SHIFTS[:, None]                # 41 x n truth indices
    inside = (idx >= 0) & (idx < len(x))
    xt = np.where(inside, np.asarray(x, dtype=np.float64)[np.clip(idx, 0, len(x) - 1)], np.nan)
    diff = xh[None, :] - xt
    ok = np.isfinite(diff)
    cnt = ok.sum(1)
    d0 = np.where(ok, diff, 0.0)
    c = d0.sum(1) / np.maximum(cnt, 1)
    ss = (np.where(ok, diff - c[:, None], 0.0) ** 2).sum(1)
    e = np.sqrt(ss / np.maximum(cnt, 1))
    e[cnt < MIN_PAIR_FRACTION * n] = np.inf
    k = int(np.argmin(e))
    if not math.isfinite(e[k]):
        return None
    delta, cb, okb = int(SHIFTS[k]), float(c[k]), ok[k]
    resid2 = np.where(okb, diff[k] - cb, 0.0) ** 2
    bounds = np.round(np.arange(ERROR_MAP_LEN + 1) * n / ERROR_MAP_LEN).astype(int)
    emap = []
    for a, b in zip(bounds[:-1], bounds[1:], strict=True):
        m = okb[a:b].sum()
        emap.append(math.sqrt(resid2[a:b].sum() / m) if m else math.nan)
    a_, b_ = xh[okb], xt[k][okb]
    vx = float(np.var(b_))
    gain = float(np.mean((a_ - a_.mean()) * (b_ - b_.mean())) / vx) if vx > 1e-12 else math.nan
    r = float(np.corrcoef(a_, b_)[0, 1]) if vx > 1e-12 and np.std(a_) > 1e-12 else math.nan
    flat = float(np.std(np.asarray(x[s0:min(s1, len(x))], dtype=np.float64)))
    return {"e": float(e[k]), "delta": delta, "c": cb, "map": emap, "gain": gain, "r": r,
            "n_pairs": int(cnt[k]), "gap_fraction": float(gap.mean()), "flat": flat}


def _log(v: float) -> float:
    return math.log(v + LABEL_FLOOR_MV)


# ------------------------------------------------------------------ one image
def _unlabelable(base: dict[str, Any], region_id: str, reason: str) -> dict[str, Any]:
    return {**base, "region_id": region_id, "lead": region_lead(region_id), "error_mv": math.nan,
            "log_error": math.nan, "error_map": [], "best_shift_ms": math.nan, "gain": math.nan,
            "offset_mv": math.nan, "label_status": "unlabelable", "reason": reason}


def label_image(cache_dir: Path, meta: dict[str, Any], truth: dict[str, np.ndarray] | None,
                truth_dev: float) -> tuple[str, list[dict], list[dict], str | None]:
    """(state, label rows, diagnostic rows, digitizer commit) for one image's cache entry."""
    base = {k: meta[k] for k in ("image_id", "record_id", "split", "source", "acquisition", "artifact_tags")}
    if (cache_dir / "failure.json").exists():
        f = load_image_failure(cache_dir / "failure.json")
        return "failed", [_unlabelable(base, rid, f"image_failed:{f.reason}") for rid in STANDARD_REGION_IDS], [], None
    if not (cache_dir / "meta.json").exists():
        return "pending", [], [], None
    res = load_digitizer_result(cache_dir)
    regions = sorted(res.regions, key=lambda r: REGION_ORDER[r.region_id])
    if res.layout_id != STANDARD_LAYOUT_ID or meta["layout"] != "standard":
        return "done", [_unlabelable(base, r.region_id, "non_standard_layout") for r in regions], [], \
            res.digitizer_commit
    rows, diags = [], []
    for reg in regions:
        sl = window_slice(reg.region_id)
        if abs(reg.sample_slice(res.fs).start - sl.start) > 1 or abs(reg.sample_slice(res.fs).stop - sl.stop) > 1:
            rows.append(_unlabelable(base, reg.region_id, "window_mismatch"))
            continue
        x = truth[region_lead(reg.region_id)]  # type: ignore[index]
        key = "II-rhythm" if reg.region_id.startswith("II-rhythm") else reg.region_id
        out = region_error(res.signals[key], x, sl.start, sl.stop)
        if out is None or any(not math.isfinite(v) for v in out["map"]):
            rows.append(_unlabelable(base, reg.region_id, "too_few_pairs"))
            continue
        rows.append({**base, "region_id": reg.region_id, "lead": region_lead(reg.region_id), "error_mv": out["e"],
                     "log_error": _log(out["e"]), "error_map": [_log(v) for v in out["map"]],
                     "best_shift_ms": out["delta"] * 1000.0 / FS, "gain": out["gain"], "offset_mv": out["c"],
                     "label_status": "ok", "reason": None})
        diags.append({"image_id": meta["image_id"], "region_id": reg.region_id, "split": meta["split"],
                      "variant": meta["variant"], "gap_fraction": out["gap_fraction"], "flat_mv": out["flat"],
                      "pearson_r": out["r"], "n_pairs": out["n_pairs"], "truth_limb_dev_mv": truth_dev})
    return "done", rows, diags, res.digitizer_commit


def _label_record(job: tuple[str, str, list[dict[str, Any]]]) -> tuple[list[tuple], str | None]:
    cache, truth_path, metas = job
    out: list[tuple] = []
    truth = None
    error = None
    for meta in metas:
        d = Path(cache) / meta["image_id"]
        if truth is None and (d / "meta.json").exists():
            try:
                truth = {k: v for k, v in load_truth(truth_path).signals.items()}
            except Exception as exc:  # noqa: BLE001 - indexed records have readable truth; report if not
                error = f"{truth_path}: {type(exc).__name__}: {exc}"
                return [], error
        out.append((meta["image_id"], *label_image(d, meta, truth, meta["truth_limb_dev_mv"])))
    return out, error


# ------------------------------------------------------------------ summary
def _dist(errors: list[float]) -> dict[str, Any]:
    a = np.asarray(errors)
    if len(a) == 0:
        return {"n": 0}
    return {"n": int(len(a)), "median_mv": float(np.median(a)), "p90_mv": float(np.percentile(a, 90)),
            **{f"share_above_{t}": float((a > t).mean()) for t in TAUS_MV}}


def summarize(rows: list[LabelRow], states: Counter, variants: dict[str, str]) -> dict[str, Any]:
    ok = [r for r in rows if r.label_status == "ok"]
    groups: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in ok:
        for dim, val in (("split", r.split), ("source", r.source), ("acquisition", r.acquisition),
                         ("variant", variants.get(r.image_id, "?")), ("lead", r.lead)):
            groups[dim][val].append(r.error_mv)
    digitized_std = [r for r in rows if not (r.reason or "").startswith(("image_failed", "non_standard"))]
    return {
        "images": dict(states),
        "regions": len(rows),
        "regions_ok": len(ok),
        "unlabelable_by_reason": dict(Counter(r.reason for r in rows if r.label_status != "ok")),
        "labelled_share_of_standard_regions": (len(ok) / len(digitized_std)) if digitized_std else None,
        "error_all": _dist([r.error_mv for r in ok]),
        "error_by": {dim: {k: _dist(v) for k, v in sorted(d.items())} for dim, d in groups.items()},
    }


# ------------------------------------------------------------------ entry point
def build_labels(cache: str | Path, index: str | Path, splits: str | Path, workers: int = 4,
                 log: ServiceLog | None = None) -> tuple[list[LabelRow], list[LabelDiagRow], dict[str, Any], str, set]:
    split = load_splits(splits)
    idx = load_index(index)
    by_record: dict[str, list[dict[str, Any]]] = defaultdict(list)
    truth_paths: dict[str, str] = {}
    root = _dataset_root(index)
    for r in idx:
        if r.record_id not in split.records:
            continue
        meta = r.model_dump()
        meta["split"] = split.records[r.record_id]
        by_record[r.record_id].append(meta)
        truth_paths[r.record_id] = str(root / r.truth_path)
    jobs = [(str(cache), truth_paths[rid], metas) for rid, metas in sorted(by_record.items())]
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(workers) as pool:
            results = list(pool.map(_label_record, jobs, chunksize=2))
    else:
        results = [_label_record(j) for j in jobs]
    rows: list[LabelRow] = []
    diags: list[LabelDiagRow] = []
    states: Counter[str] = Counter()
    commits: set[str] = set()
    variants = {r.image_id: f"{r.group}/{r.variant}" for r in idx}
    for (out, error), (rid, _) in zip(results, sorted(by_record.items()), strict=True):
        if error:
            raise RuntimeError(f"record {rid}: ground truth could not be read: {error}")
        for _iid, state, lrows, drows, commit in out:
            states[state] += 1
            if commit:
                commits.add(commit)
            rows.extend(LabelRow(**d) for d in lrows)
            diags.extend(LabelDiagRow(**d) for d in drows)
    key = {r.image_id: (r.record_id, r.variant) for r in idx}
    rows.sort(key=lambda r: (key[r.image_id], REGION_ORDER[r.region_id]))
    diags.sort(key=lambda r: (key[r.image_id], REGION_ORDER[r.region_id]))
    summary = summarize(rows, states, variants)
    summary["split_hash"] = split.hash
    return rows, diags, summary, split.hash, commits


def _dataset_root(index: str | Path) -> Path:
    from .engine import _dataset_root as root

    return root(str(index))


def cache_fingerprint(cache: str | Path, image_ids: list[str]) -> str:
    from .engine import entry_state

    return sha256_json(sorted((i, entry_state(Path(cache), i)) for i in image_ids))


def run(cache: str, index: str, splits: str, out: str, workers: int = 4, force: bool = False) -> int:
    log = ServiceLog("labels")
    split = load_splits(splits)
    ids = [r.image_id for r in load_index(index)]
    inputs = {"index_sha256": sha256_file(index), "split_hash": split.hash,
              "cache_entries": cache_fingerprint(cache, ids), "service": "labels/1"}
    out_p = Path(out)
    if not force and is_fresh(out_p, inputs):
        log.info(f"{out} is up to date with its inputs; skipped (use --force to rebuild)")
        return 0
    rows, diags, summary, shash, commits = build_labels(cache, index, splits, workers, log)
    if len(commits) > 1:
        raise RuntimeError(f"the cache mixes digitizer commits {sorted(commits)}")
    prov = provenance(split_hash=shash, digitizer_commit=next(iter(commits), None))
    save_labels(rows, out_p, prov)
    save_label_diag(diags, out_p.parent / "label_diagnostics.parquet", prov)
    write_json(out_p.parent / "labels_summary.json", summary)
    write_stamp(out_p, inputs)
    ea = summary["error_all"]
    log.event("done", echo=f"{summary['regions']} regions from {dict(summary['images'])} images: "
                           f"{summary['regions_ok']} ok, unlabelable {summary['unlabelable_by_reason']}; "
                           f"median error {ea.get('median_mv', float('nan')):.3f} mV, "
                           f"share > 0.1 mV {ea.get('share_above_0.1', float('nan')):.3f}", summary=summary)
    return 0
