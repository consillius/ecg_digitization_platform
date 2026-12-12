"""E2 Evaluator: every metric, table and figure of the write-up from test-split predictions, labels
and calibration (design contract, sections 3 E2, 6.10 and 8).

    ecgqg evaluate --pred predictions/ [more dirs] --labels labels.parquet \
                   --calibration calib/ens_v1.json [calib/baseline1.json ...] --out results/ \
                   [--model ens_v1] [--diagnostics label_diagnostics.parquet] \
                   [--cache cache/ --index index.parquet] [--runtime-out out/ ...]

Inputs
  --pred         directories; every test_*.parquet in them is one scorer's test predictions (model,
                 ablation, single member, baseline). Other files are not read.
  --labels       the label table; only its test rows are used (the table holds every split).
  --calibration  calibration.json files (C3), one per calibrated scorer; its strict-variant
                 thresholds are read from the report beside it.
  --model        the scorer the guarantee and the success criteria are about (default: the first
                 calibration's model).
  --diagnostics  label_diagnostics.parquet (B4), for SNR and Pearson; default beside --labels.
  --cache, --index  the digitizer cache and an index whose stamp names the dataset root holding the
                 test truth: needed for repair (true error of every rebuilt lead), the example
                 overlays of Figure 4 and the runtime consistency check.
  --runtime-out  output folders of `ecgqg run` on test pages: the Stage 4 consistency check (the
                 runtime's statuses against the gate decisions computed here) and Mac timings.

Refused (exit 2, nothing written): a prediction row outside the test split; a scorer's test
predictions that do not cover the labelled test regions exactly; predictions, labels or a
calibration made with another split file or another digitizer; two tables of one scorer; a
calibration for a scorer with no test predictions. Optional inputs that are absent only leave
their results out, and metrics.json says which.

Outputs (results/)
  metrics.json         every number, the inputs and their hashes, the success criteria of section 1
  tables/*.csv         one table per result (operating_points, breakdown, ranking, localisation,
                       bound_coverage, error_anatomy, quality, repair, consistency, runtime)
  figures/fig1..6.png  the six figures of section 8.2
  report.md            the numbers in readable form
  digest.txt           sha256 of metrics.json (without its timestamp) and the tables, so a rerun can
                       be compared byte for byte

Definitions used here (beyond the contract's)
  Intervals are 90 % record-level bootstrap intervals (records resampled with all their regions,
  1,000 draws, seed 0, the same draws for every scorer and point).
  SNR (dB) of a region = 20 log10(truth spread / error), both offset-free over the window at the
  best shift, i.e. 20 log10(flat_mv / error_mv) from the label diagnostics.
  Error anatomy follows 8.1 (scale: |gain - 1| > 5 %; timing: best shift at the 40 ms limit; shape:
  the rest, scale checked first). Because a least-squares gain shrinks whenever the shape is wrong,
  a second grouping counts a scale error only when Pearson r >= 0.9 as well.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

EVALUATOR_VERSION = "1.0"
LABEL_FLOOR_MV = 0.01
DETECT_TAUS = (0.05, 0.1, 0.2)
GAIN_OFF = 0.05
SHIFT_LIMIT_MS = 40.0
SHAPE_OK_R = 0.9
N_BOOT = 1000
BOOT_SEED = 0
CI = (5.0, 95.0)


class EvaluateError(RuntimeError):
    pass


# ------------------------------------------------------------------ inputs
@dataclass
class TestSet:
    keys: list[tuple[str, str]]
    image_id: np.ndarray
    region_id: np.ndarray
    record_id: np.ndarray
    lead: np.ndarray
    acquisition: np.ndarray
    tags: list[list[str]]
    err: np.ndarray
    log_err: np.ndarray
    maps: np.ndarray
    gain: np.ndarray
    shift_ms: np.ndarray
    split_hash: str
    digitizer_commit: str | None
    n_unlabelable: int
    unlabelable_reasons: dict[str, int]
    pos: dict[tuple[str, str], int] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.keys)


@dataclass
class Scorer:
    model_id: str
    path: Path
    u: np.ndarray
    sigma: np.ndarray
    maps: np.ndarray | None
    members: np.ndarray
    report: dict[str, Any] | None
    calibration: Any = None                 # contracts.CalibrationFile
    calibration_path: Path | None = None
    strict: dict[str, dict[str, Any]] | None = None


def load_test(labels: str | Path) -> TestSet:
    from collections import Counter

    from ecgqg.contracts import load_labels, read_provenance

    prov = read_provenance(labels)
    if not prov.split_hash:
        raise EvaluateError(f"{labels}: no split hash in its provenance")
    rows = [r for r in load_labels(labels) if r.split == "test"]
    ok = [r for r in rows if r.label_status == "ok"]
    if not ok:
        raise EvaluateError(f"{labels}: no labelled test region")
    keys = [(r.image_id, r.region_id) for r in ok]
    t = TestSet(keys=keys, image_id=np.array([r.image_id for r in ok]), region_id=np.array([r.region_id for r in ok]),
                record_id=np.array([r.record_id for r in ok]), lead=np.array([r.lead for r in ok]),
                acquisition=np.array([r.acquisition for r in ok]), tags=[list(r.artifact_tags) for r in ok],
                err=np.array([r.error_mv for r in ok]), log_err=np.array([r.log_error for r in ok]),
                maps=np.array([r.error_map for r in ok]), gain=np.array([r.gain for r in ok]),
                shift_ms=np.array([r.best_shift_ms for r in ok]), split_hash=prov.split_hash,
                digitizer_commit=prov.digitizer_commit, n_unlabelable=len(rows) - len(ok),
                unlabelable_reasons=dict(Counter(r.reason for r in rows if r.label_status != "ok")))
    t.pos = {k: i for i, k in enumerate(keys)}
    return t


def _check_prov(prov: Any, test: TestSet, what: str) -> None:
    if prov.split_hash != test.split_hash:
        raise EvaluateError(f"{what} was made with split hash {prov.split_hash!r}; the labels with {test.split_hash!r}")
    if prov.digitizer_commit != test.digitizer_commit:
        raise EvaluateError(f"{what} is from digitizer {prov.digitizer_commit!r}; the labels from "
                            f"{test.digitizer_commit!r}")


def load_scorers(pred_dirs: list[str], test: TestSet) -> dict[str, Scorer]:
    from ecgqg.contracts import load_predictions, read_provenance

    files = sorted({p for d in pred_dirs for p in Path(d).glob("test_*.parquet")})
    if not files:
        raise EvaluateError(f"no test_*.parquet in {pred_dirs}")
    out: dict[str, Scorer] = {}
    for f in files:
        _check_prov(read_provenance(f), test, str(f))
        rows = load_predictions(f)
        other = {r.split for r in rows} - {"test"}
        if other:
            raise EvaluateError(f"{f}: holds predictions of the {sorted(other)} split(s); the evaluator reads "
                                f"only the test split")
        models = {r.model_id for r in rows}
        if len(models) != 1:
            raise EvaluateError(f"{f}: {len(models)} models in one table")
        mid = models.pop()
        if mid in out:
            raise EvaluateError(f"{mid}: two test tables ({out[mid].path}, {f})")
        idx = np.array([test.pos.get((r.image_id, r.region_id), -1) for r in rows])
        if (idx < 0).any() or len(set(idx.tolist())) != len(rows) or len(rows) != len(test):
            unl = int((idx < 0).sum())
            raise EvaluateError(f"{f}: does not cover the labelled test regions exactly ({len(rows)} rows for "
                                f"{len(test)} regions, {unl} without an ok label)")
        u = np.empty(len(test))
        u[idx] = [r.u for r in rows]
        if np.isnan(u).any():
            raise EvaluateError(f"{f}: NaN score")
        sig = np.empty(len(test))
        sig[idx] = [r.sigma for r in rows]
        has_map = all(r.error_map_pred for r in rows)
        maps = None
        if has_map:
            maps = np.empty((len(test), len(rows[0].error_map_pred)))
            maps[idx] = [r.error_map_pred for r in rows]
        k = max(len(r.members) for r in rows)
        mem = np.full((len(test), k), np.nan)
        mem[idx] = [r.members + [math.nan] * (k - len(r.members)) for r in rows]
        rep_p = f.parent / f"{f.name}.report.json"
        out[mid] = Scorer(mid, f, u, sig, maps, mem, json.loads(rep_p.read_text()) if rep_p.exists() else None)
    return out


def attach_calibrations(cal_files: list[str], scorers: dict[str, Scorer], test: TestSet) -> None:
    from ecgqg.contracts import load_calibration

    for c in cal_files:
        cal = load_calibration(c)
        if cal.model_id not in scorers:
            raise EvaluateError(f"{c}: calibration of {cal.model_id!r}, which has no test predictions")
        if cal.split_hash != test.split_hash or cal.digitizer_commit != test.digitizer_commit:
            raise EvaluateError(f"{c}: calibrated with another split file or digitizer than the labels")
        s = scorers[cal.model_id]
        if s.calibration is not None:
            raise EvaluateError(f"{cal.model_id}: two calibrations ({s.calibration_path}, {c})")
        s.calibration, s.calibration_path = cal, Path(c)
        rep = Path(c).parent / f"{Path(c).name}.report.json"
        if rep.exists():
            r = json.loads(rep.read_text())
            if r.get("units", "regions") == "regions" and "strict" in r:
                s.strict = r["strict"]["points"]


# ------------------------------------------------------------------ statistics
def accepted_at(u: np.ndarray, op: Any) -> np.ndarray:
    if op.accept_none or not math.isfinite(op.threshold_u):
        return np.zeros(len(u), bool)
    return u <= op.threshold_u


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import spearmanr

    if len(a) < 3 or len(np.unique(a)) < 2 or len(np.unique(b)) < 2:     # u may hold +inf (an unscorable region)
        return math.nan
    return float(spearmanr(a, b).statistic)


class Bootstrap:
    """Record-level bootstrap: B draws of record counts, shared by every scorer and point."""

    def __init__(self, record_id: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> None:
        recs, self.ridx = np.unique(record_id, return_inverse=True)
        self.R = len(recs)
        rng = np.random.default_rng(seed)
        self.W = rng.multinomial(self.R, np.full(self.R, 1.0 / self.R), size=n_boot).astype(np.float64)

    def sums(self, mask: np.ndarray) -> np.ndarray:
        return self.W @ np.bincount(self.ridx, weights=mask.astype(np.float64), minlength=self.R)

    def ratio_ci(self, num: np.ndarray, den: np.ndarray) -> tuple[float, float]:
        a, b = self.sums(num), self.sums(den)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.where(b > 0, a / b, np.nan)
        r = r[np.isfinite(r)]
        if not len(r):
            return (math.nan, math.nan)
        lo, hi = np.percentile(r, CI)
        return (float(lo), float(hi))


def gate_stats(u: np.ndarray, err: np.ndarray, op: Any, boot: Bootstrap | None,
               subset: np.ndarray | None = None) -> dict[str, Any]:
    sub = np.ones(len(u), bool) if subset is None else subset
    acc = accepted_at(u, op) & sub
    bad = err > op.tau_mv
    n, a, b = int(sub.sum()), int(acc.sum()), int((acc & bad).sum())
    out = {"n": n, "accepted": a, "bad_accepted": b, "yield": a / n if n else math.nan,
           "far": b / a if a else 0.0, "bad_share": float((bad & sub).sum() / n) if n else math.nan,
           "flagged_bad_share": float((bad & sub & ~acc).sum() / (n - a)) if n - a else math.nan}
    if boot is not None:
        out["far_ci"] = boot.ratio_ci(acc & bad, acc)
        out["yield_ci"] = boot.ratio_ci(acc, sub)
    return out


# ------------------------------------------------------------------ the results
def operating_points(test: TestSet, scorers: dict[str, Scorer], boot: Bootstrap) -> list[dict[str, Any]]:
    """Guarantee check and yield (8.1) at every calibrated point, main and strict thresholds."""
    from ecgqg.contracts import OperatingPoint

    rows = []
    for s in scorers.values():
        if s.calibration is None:
            continue
        for op in s.calibration.operating_points:
            variants = [("regions", op)]
            if s.strict and op.name in s.strict:
                st = s.strict[op.name]
                variants.append(("strict", OperatingPoint(**{**op.model_dump(), "threshold_u": st["threshold_u"],
                                                             "accept_none": st["accept_none"],
                                                             "calib_yield": st["calib_yield"],
                                                             "calib_far": st["calib_far"]})))
            for units, p in variants:
                g = gate_stats(s.u, test.err, p, boot)
                rows.append({"model": s.model_id, "units": units, "point": op.name, "tau_mv": op.tau_mv,
                             "alpha": op.alpha, "delta": op.delta, "accept_none": p.accept_none,
                             "threshold_u": p.threshold_u if not p.accept_none else None,
                             "calib_yield": p.calib_yield, "calib_far": p.calib_far, "test_n": g["n"],
                             "test_accepted": g["accepted"], "test_bad_accepted": g["bad_accepted"],
                             "test_yield": g["yield"], "yield_lo": g["yield_ci"][0], "yield_hi": g["yield_ci"][1],
                             "test_far": g["far"], "far_lo": g["far_ci"][0], "far_hi": g["far_ci"][1],
                             "far_le_alpha": g["far"] <= op.alpha, "test_bad_share": g["bad_share"]})
    return rows


def _point(s: Scorer, name: str) -> Any:
    for op in s.calibration.operating_points:
        if op.name == name:
            return op
    raise EvaluateError(f"{s.model_id}: no operating point {name!r}")


def breakdown(test: TestSet, scorers: dict[str, Scorer], boot: Bootstrap, point: str) -> list[dict[str, Any]]:
    """Yield and false-accept rate per acquisition type and per artifact tag (8.1)."""
    groups: dict[tuple[str, str], np.ndarray] = {}
    for acq in sorted(set(test.acquisition.tolist())):
        groups[("acquisition", acq)] = test.acquisition == acq
    tags = sorted({t for ts in test.tags for t in ts})
    for tag in tags:
        groups[("artifact_tag", tag)] = np.array([tag in ts for ts in test.tags])
    groups[("artifact_tag", "(none)")] = np.array([not ts for ts in test.tags])
    rows = []
    for s in scorers.values():
        if s.calibration is None:
            continue
        op = _point(s, point)
        for (kind, name), m in groups.items():
            g = gate_stats(s.u, test.err, op, boot, m)
            rows.append({"model": s.model_id, "point": point, "group_kind": kind, "group": name, "n": g["n"],
                         "records": int(len(set(test.record_id[m].tolist()))), "bad_share": g["bad_share"],
                         "accepted": g["accepted"], "yield": g["yield"], "yield_lo": g["yield_ci"][0],
                         "yield_hi": g["yield_ci"][1], "far": g["far"], "far_lo": g["far_ci"][0],
                         "far_hi": g["far_ci"][1], "far_le_alpha": g["far"] <= op.alpha})
    return rows


def ranking(test: TestSet, scorers: dict[str, Scorer]) -> list[dict[str, Any]]:
    """Spearman ρ and AUROC (6.10) on all test regions and on the gain-off regions (6.12)."""
    from ecgqg.learn.metrics import auroc

    gain_off = np.isfinite(test.gain) & (np.abs(test.gain - 1) > GAIN_OFF)
    rows = []
    for s in scorers.values():
        for subset, m in (("all", np.ones(len(test), bool)), ("gain_off_5pct", gain_off)):
            r = {"model": s.model_id, "subset": subset, "n": int(m.sum()),
                 "spearman": spearman(s.u[m], test.log_err[m]),
                 "mae_log": float(np.mean(np.abs(s.u[m] - test.log_err[m])))}
            for t in DETECT_TAUS:
                r[f"auroc@{t}"] = auroc(s.u[m], test.err[m] > t)
                r[f"bad_share@{t}"] = float((test.err[m] > t).mean())
            rows.append(r)
    return rows


def localisation(test: TestSet, scorers: dict[str, Scorer]) -> list[dict[str, Any]]:
    """The map head's hit rate on bad regions (6.10), with the hit rate of a random slice beside it."""
    from ecgqg.learn.metrics import localisation_hit_rate

    rows = []
    slice_err = np.exp(test.maps) - LABEL_FLOOR_MV
    for s in scorers.values():
        if s.maps is None:
            continue
        for t in DETECT_TAUS:
            bad = test.err > t
            rows.append({"model": s.model_id, "tau_mv": t, "bad_regions": int(bad.sum()),
                         "hit_rate": localisation_hit_rate(s.maps, test.maps, test.err, t),
                         "random_slice_hit_rate": float((slice_err[bad] > t).mean()) if bad.any() else math.nan})
    return rows


def bound_coverage(test: TestSet, scorers: dict[str, Scorer], point: str) -> list[dict[str, Any]]:
    """Share of test regions whose true error is within the reported bound q̂·exp(u) − 0.01 (7.3)."""
    rows = []
    for s in scorers.values():
        if s.calibration is None:
            continue
        op = _point(s, point)
        b = np.maximum(op.q_hat * np.exp(s.u) - LABEL_FLOOR_MV, 0.0)
        acc = accepted_at(s.u, op)
        for subset, m in (("all", np.ones(len(test), bool)), ("accepted", acc), ("flagged", ~acc)):
            if not m.any():
                continue
            rows.append({"model": s.model_id, "subset": subset, "n": int(m.sum()), "q_hat": op.q_hat,
                         "coverage": float((test.err[m] <= b[m]).mean()), "target": 0.90,
                         "median_bound_mv": float(np.median(b[m])), "median_error_mv": float(np.median(test.err[m]))})
    return rows


def anatomy_classes(test: TestSet, pearson: np.ndarray | None) -> dict[str, np.ndarray]:
    scale = np.isfinite(test.gain) & (np.abs(test.gain - 1) > GAIN_OFF)
    timing = np.abs(test.shift_ms) >= SHIFT_LIMIT_MS - 1e-6
    out = {"contract": np.where(scale, "scale", np.where(timing, "timing", "shape"))}
    if pearson is not None:
        scale2 = scale & np.isfinite(pearson) & (pearson >= SHAPE_OK_R)
        out["shape_checked"] = np.where(scale2, "scale", np.where(timing, "timing", "shape"))
    return out


def error_anatomy(test: TestSet, scorers: dict[str, Scorer], point: str,
                  pearson: np.ndarray | None) -> list[dict[str, Any]]:
    """Bad regions by kind of failure, and the share of each that each scorer flags (8.1)."""
    rows = []
    classes = anatomy_classes(test, pearson)
    for s in scorers.values():
        if s.calibration is None:
            continue
        op = _point(s, point)
        bad = test.err > op.tau_mv
        flagged = ~accepted_at(s.u, op)
        for grouping, cls in classes.items():
            for kind in ("scale", "timing", "shape"):
                m = bad & (cls == kind)
                rows.append({"model": s.model_id, "grouping": grouping, "kind": kind, "bad_regions": int(m.sum()),
                             "share_of_bad": float(m.sum() / bad.sum()) if bad.any() else math.nan,
                             "caught": int((m & flagged).sum()),
                             "caught_share": float((m & flagged).sum() / m.sum()) if m.any() else math.nan,
                             "median_error_mv": float(np.median(test.err[m])) if m.any() else math.nan,
                             "missed_median_error_mv": float(np.median(test.err[m & ~flagged]))
                             if (m & ~flagged).any() else math.nan})
    return rows


def load_diagnostics(path: Path, test: TestSet) -> dict[str, np.ndarray]:
    from ecgqg.contracts import load_label_diag, read_provenance

    _check_prov(read_provenance(path), test, str(path))
    flat = np.full(len(test), np.nan)
    r = np.full(len(test), np.nan)
    found = 0
    for d in load_label_diag(path):
        i = test.pos.get((d.image_id, d.region_id))
        if i is None:
            continue
        flat[i], r[i] = d.flat_mv, d.pearson_r
        found += 1
    if found != len(test):
        raise EvaluateError(f"{path}: diagnostics for {found} of {len(test)} labelled test regions")
    with np.errstate(divide="ignore"):
        snr = 20 * np.log10(flat / np.maximum(test.err, 1e-9))
    return {"flat_mv": flat, "pearson_r": r, "snr_db": snr}


def quality(test: TestSet, scorers: dict[str, Scorer], point: str, diag: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    """The digitizer's SNR and Pearson r on all test regions against the accepted ones only (8.1)."""
    rows = []

    def row(model: str, subset: str, m: np.ndarray) -> dict[str, Any]:
        snr, r = diag["snr_db"][m], diag["pearson_r"][m]
        r = r[np.isfinite(r)]
        snr = snr[np.isfinite(snr)]
        return {"model": model, "subset": subset, "n": int(m.sum()),
                "snr_db_median": float(np.median(snr)) if len(snr) else math.nan,
                "snr_db_mean": float(np.mean(snr)) if len(snr) else math.nan,
                "snr_db_p10": float(np.percentile(snr, 10)) if len(snr) else math.nan,
                "pearson_median": float(np.median(r)) if len(r) else math.nan,
                "pearson_mean": float(np.mean(r)) if len(r) else math.nan,
                "pearson_p10": float(np.percentile(r, 10)) if len(r) else math.nan,
                "share_r_below_0.9": float((r < SHAPE_OK_R).mean()) if len(r) else math.nan,
                "error_mv_median": float(np.median(test.err[m])) if m.any() else math.nan}

    rows.append(row("(none)", "all", np.ones(len(test), bool)))
    for s in scorers.values():
        if s.calibration is None:
            continue
        acc = accepted_at(s.u, _point(s, point))
        rows.append(row(s.model_id, "accepted", acc))
        rows.append(row(s.model_id, "flagged", ~acc))
    return rows


# ------------------------------------------------------------------ page-level: repair, overlays, runtime
class Pages:
    """The cached digitizer results and test truth, and the gate decisions for one scorer."""

    def __init__(self, cache: Path, index: Path, test: TestSet, scorer: Scorer) -> None:
        from ecgqg.build.labels import _dataset_root
        from ecgqg.contracts import load_index

        self.cache, self.test, self.s = cache, test, scorer
        root = _dataset_root(index)
        self.rows = {r.image_id: r for r in load_index(index)}
        self.truth_path = {r.record_id: root / r.truth_path for r in self.rows.values()}
        self._truth: dict[str, dict[str, np.ndarray]] = {}
        self.by_image: dict[str, list[int]] = defaultdict(list)
        for i, iid in enumerate(test.image_id.tolist()):
            self.by_image[iid].append(i)

    def images(self) -> list[str]:
        return sorted(self.by_image)

    def result(self, image_id: str) -> Any:
        from ecgqg.contracts import load_digitizer_result

        return load_digitizer_result(self.cache / image_id)

    def truth(self, record_id: str) -> dict[str, np.ndarray]:
        from ecgqg.build.dataset import load_truth

        if record_id not in self._truth:
            p = self.truth_path[record_id]
            if not p.exists():
                raise EvaluateError(f"no truth for record {record_id} at {p}")
            self._truth = {record_id: load_truth(p).signals}      # records are visited in order: keep one
        return self._truth[record_id]

    def scores(self, image_id: str, u: np.ndarray | None = None) -> Any:
        from ecgqg.runtime.inspector import RegionScore, RegionScores

        u = self.s.u if u is None else u
        out = RegionScores(image_id)
        for i in self.by_image.get(image_id, []):
            emap = self.s.maps[i].tolist() if self.s.maps is not None else []
            out.regions[str(self.test.region_id[i])] = RegionScore(float(u[i]), float(self.s.sigma[i]), emap,
                                                                    self.s.members[i][np.isfinite(self.s.members[i])].tolist())
        return out

    def decide(self, image_id: str, op: Any, result: Any = None) -> tuple[Any, Any]:
        from ecgqg.runtime.gate import decide

        result = self.result(image_id) if result is None else result
        return result, decide(self.scores(image_id), result, op)


def repair_eval(pages: Pages, op: Any, log: Any = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Every rebuildable flagged limb lead on the test pages (7.5): its true error, applied or not."""
    from ecgqg.build.labels import region_error
    from ecgqg.contracts.versions import STANDARD_LAYOUT_ID
    from ecgqg.core.lead_algebra import repair, window_slice

    rows: list[dict[str, Any]] = []
    t0 = time.time()
    order = sorted(pages.images(), key=lambda i: (pages.rows[i].record_id, i))
    mismatch = 0
    for n, iid in enumerate(order):
        result, dec = pages.decide(iid, op)
        if result.layout_id != STANDARD_LAYOUT_ID or op.accept_none:
            continue
        accepted = {rid for rid, r in dec.regions.items() if r["accepted"]}
        bounds = {rid: dec.regions[rid]["bound"] for rid in accepted}
        reps = repair(result.signals, accepted, bounds, result.layout_id, result.fs)
        if not reps:
            continue
        rec = pages.rows[iid].record_id
        truth = pages.truth(rec)
        for lead, rp in sorted(reps.items()):
            sl = window_slice(lead)
            rebuilt = region_error(rp.signal, truth[lead], sl.start, sl.stop)
            i = pages.test.pos.get((iid, lead))
            applied = rp.bound_mv is not None and rp.bound_mv <= op.tau_mv
            mismatch += int(applied != (dec.leads[lead].status == "repaired"))
            rows.append({"image_id": iid, "record_id": rec, "acquisition": pages.rows[iid].acquisition, "lead": lead,
                         "sources": "+".join(sorted(rp.sources)), "bound_mv": rp.bound_mv, "applied": applied,
                         "u": float(pages.s.u[i]) if i is not None else None,
                         "digitizer_error_mv": float(pages.test.err[i]) if i is not None else None,
                         "rebuilt_error_mv": rebuilt["e"] if rebuilt else None})
        if log and (n + 1) % 500 == 0:
            log.info(f"repair: {n + 1}/{len(order)} pages, {time.time() - t0:.0f} s")
    if mismatch:
        raise EvaluateError(f"repair: {mismatch} lead(s) where the gate's repaired status differs from the "
                            f"bound <= tau rule recomputed here")

    def summ(rs: list[dict[str, Any]]) -> dict[str, Any]:
        e = np.array([r["rebuilt_error_mv"] for r in rs if r["rebuilt_error_mv"] is not None])
        d = np.array([r["digitizer_error_mv"] for r in rs if r["rebuilt_error_mv"] is not None
                      and r["digitizer_error_mv"] is not None])
        e2 = np.array([r["rebuilt_error_mv"] for r in rs if r["rebuilt_error_mv"] is not None
                       and r["digitizer_error_mv"] is not None])
        b = np.array([r["bound_mv"] for r in rs if r["rebuilt_error_mv"] is not None])
        if not len(e):
            return {"n": len(rs)}
        return {"n": len(rs), "pages": len({r["image_id"] for r in rs}),
                "error_median_mv": float(np.median(e)), "error_p90_mv": float(np.percentile(e, 90)),
                "share_le_tau": float((e <= op.tau_mv).mean()), "bound_holds": float((e <= b).mean()),
                "digitizer_error_median_mv": float(np.median(d)) if len(d) else None,
                "improved_share": float((e2 < d).mean()) if len(d) else None,
                "by_lead": {ld: int(sum(1 for r in rs if r["lead"] == ld)) for ld in sorted({r["lead"] for r in rs})}}

    applied = [r for r in rows if r["applied"]]
    flagged_limb = 0
    for iid in pages.images():
        for i in pages.by_image[iid]:
            if pages.test.lead[i] in ("I", "II", "III", "aVR", "aVL", "aVF") and "#" not in pages.test.region_id[i]:
                flagged_limb += int(not accepted_at(pages.s.u[i:i + 1], op)[0])
    return rows, {"point": op.name, "tau_mv": op.tau_mv, "flagged_limb_regions": flagged_limb,
                  "rebuildable": summ(rows), "applied": summ(applied),
                  "not_applied": summ([r for r in rows if not r["applied"]]), "seconds": round(time.time() - t0, 1)}


def consistency(pages: Pages, runtime_outs: list[str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Stage 4 exit check: the runtime's per-lead statuses against the gate decisions computed here
    from the build path (cache + stored scores) with the same calibration and operating point."""
    from ecgqg.contracts import load_calibration

    rows: list[dict[str, Any]] = []
    runs = []
    for out in runtime_outs:
        o = Path(out)
        info = json.loads((o / "run_info.json").read_text())
        bdir = Path(info["bundle"]["dir"])
        cal = load_calibration(bdir / "calibration.json")
        op = next(p for p in cal.operating_points if p.name == info["operating_point"]["name"])
        n_pages = 0
        for sp in sorted(o.glob("*/summary.json")):
            summ = json.loads(sp.read_text())
            iid = summ["image_id"]
            cached = (pages.cache / iid / "meta.json").exists()
            if summ["status"] != "processed" or iid not in pages.by_image or not cached:
                continue
            n_pages += 1
            _, dec = pages.decide(iid, op)
            for lead, d in summ["leads"].items():
                e = dec.leads[lead]
                rows.append({"run": str(o), "bundle": info["bundle"]["version"], "page": sp.parent.name,
                             "image_id": iid, "lead": lead, "runtime_status": d["status"], "evaluator_status": e.status,
                             "match": d["status"] == e.status, "runtime_u": d["u"], "evaluator_u": e.u,
                             "threshold_u": op.threshold_u})
        rr = [r for r in rows if r["run"] == str(o)]
        runs.append({"run": str(o), "bundle": info["bundle"]["version"],
                     "calibrated": info.get("calibration", {}).get("calibrated"), "pages": n_pages, "leads": len(rr),
                     "match": int(sum(r["match"] for r in rr)),
                     "match_share": float(np.mean([r["match"] for r in rr])) if rr else math.nan})
    return rows, {"runs": runs}


def runtime_timing(test: TestSet, ledger: Path | None, scorer: Scorer,
                   runtime_outs: list[str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Seconds per image for the digitizer and the inspector (8.1)."""
    rows: list[dict[str, Any]] = []
    out: dict[str, Any] = {}
    test_ids = set(test.image_id.tolist())
    if ledger is not None and ledger.exists():
        run, secs = None, []
        for line in ledger.read_text().splitlines():
            d = json.loads(line)
            if d.get("kind") == "run" and run is None:
                run = d
            elif d.get("kind") == "image" and d.get("split") == "test" and d.get("status") == "done":
                secs.append(float(d["seconds"]))
        if secs:
            s = np.array(secs)
            rows.append({"stage": "digitizer", "machine": (run or {}).get("device_class", "?"),
                         "placement": (run or {}).get("placement"), "workers": (run or {}).get("workers"),
                         "images": len(s), "median_s": float(np.median(s)), "p90_s": float(np.percentile(s, 90)),
                         "mean_s": float(s.mean()), "source": str(ledger)})
    rep = scorer.report
    if rep and rep.get("regions_per_s"):
        per_page = len(test) / max(len(test_ids), 1)
        machine = rep["device"].get("gpu") or rep["device"]["device"]
        rows.append({"stage": "inspector (batched scoring)", "machine": machine,
                     "placement": rep["device"].get("amp_dtype"), "workers": None, "images": len(test_ids),
                     "median_s": per_page / rep["regions_per_s"], "p90_s": None,
                     "mean_s": rep["seconds"] / max(len(test_ids), 1), "source": str(scorer.path) + ".report.json"})
    for o in runtime_outs:
        tim = defaultdict(list)
        dev = json.loads((Path(o) / "run_info.json").read_text())["machine"]
        for ip in sorted(Path(o).glob("*/inspection.json")):
            d = json.loads(ip.read_text())
            if d.get("status") != "processed":
                continue
            for k in ("digitize_s", "inspect_s", "total_s"):
                tim[k].append(d["timings"][k])
        for k, stage in (("digitize_s", "digitizer"), ("inspect_s", "inspector (one page)"), ("total_s", "whole page")):
            if tim[k]:
                s = np.array(tim[k])
                rows.append({"stage": stage, "machine": f"{dev['scorer']['device']} (ecgqg run)",
                             "placement": dev["digitizer"].get("placement"), "workers": 1, "images": len(s),
                             "median_s": float(np.median(s)), "p90_s": float(np.percentile(s, 90)),
                             "mean_s": float(s.mean()), "source": str(o)})
    out["rows"] = len(rows)
    return rows, out


PACKAGE_FILES = ("summary.json", "signals.csv", "signals.hea", "signals.dat", "signals_digitizer.csv", "overlay.png")


def package_check(out: Path) -> dict[str, Any]:
    """Success criterion 3: every input of an `ecgqg run` has a package, and a processed page's
    package has every file of section 4.7."""
    rep = json.loads((out / "run_report.json").read_text())
    info = json.loads((out / "run_info.json").read_text())
    problems = []
    for im in rep["images"]:
        d = out / im["package"]
        if not (d / "summary.json").exists():
            problems.append(f"{im['source_path']}: no package")
        elif im["status"] == "processed":
            problems += [f"{im['package']}/{f} missing" for f in PACKAGE_FILES if not (d / f).exists()]
    return {"run": str(out), "bundle": info["bundle"]["version"],
            "calibrated": bool(info.get("calibration", {}).get("calibrated")), "n_images": rep["n_images"],
            "packaged": sum((out / im["package"] / "summary.json").exists() for im in rep["images"]),
            "counts": rep["counts_by_status"], "complete": not problems, "problems": problems}


def pick_examples(pages: Pages, op: Any, repairs: list[dict[str, Any]]) -> dict[str, str]:
    """Figure 4's pages, chosen by rule: a scan with every lead accepted (median worst score); the
    applied repair with the smallest true error; and, from another record, a page whose only
    non-accepted region is a chest lead (never repaired) with suspect spans, the one of median
    true error among such pages."""
    test, u = pages.test, pages.s.u
    acc = accepted_at(u, op)
    per_img: dict[str, list[int]] = pages.by_image
    full = [i for i in pages.images() if len(per_img[i]) == 16 and acc[per_img[i]].all()
            and pages.rows[i].acquisition == "scan"]
    out: dict[str, str] = {}
    if full:
        out["accepted"] = sorted(full, key=lambda i: float(np.max(u[per_img[i]])))[len(full) // 2]
    good = [r for r in repairs if r["applied"] and r["rebuilt_error_mv"] is not None]
    if good:
        out["repaired"] = min(good, key=lambda r: r["rebuilt_error_mv"])["image_id"]
    skip = {pages.rows[out["repaired"]].record_id} if "repaired" in out else set()
    cut = math.log(op.tau_mv + LABEL_FLOOR_MV)
    one = []
    for i in pages.images():
        idx = per_img[i]
        rej = [j for j in idx if not acc[j]]
        if len(idx) != 16 or len(rej) != 1 or pages.rows[i].record_id in skip:
            continue
        j = rej[0]
        if str(test.lead[j]).startswith("V") and pages.s.maps is not None and (pages.s.maps[j] > cut).any():
            one.append((float(test.err[j]), i))
    if one:
        out["flagged"] = sorted(one)[len(one) // 2][1]
    return out


# ------------------------------------------------------------------ writing
def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    cols: list[str] = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(r.get(k)) for k in cols})


def _fmt(v: Any) -> Any:
    if isinstance(v, float):
        return "" if math.isnan(v) else f"{v:.6g}"
    if isinstance(v, (list, tuple)):
        return json.dumps(v)
    return v


def _clean(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if math.isnan(f) else (f if math.isfinite(f) else ("inf" if f > 0 else "-inf"))
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _sha(path: str | Path) -> str:
    from ecgqg.contracts import sha256_file

    return sha256_file(path)


# ------------------------------------------------------------------ entry point
def evaluate(pred: list[str], labels: str, calibration: list[str], out: str, model: str | None = None,
             diagnostics: str | None = None, cache: str | None = None, index: str | None = None,
             runtime_out: list[str] | None = None, ledger: str | None = None, log: Any = None) -> dict[str, Any]:
    from ecgqg.eval import figures

    t_start = time.time()
    runtime_out = runtime_out or []
    out_p = Path(out)
    test = load_test(labels)
    scorers = load_scorers(pred, test)
    attach_calibrations(calibration, scorers, test)
    if not any(s.calibration for s in scorers.values()):
        raise EvaluateError("no calibration given")
    model = model or next(s.model_id for s in scorers.values() if s.calibration_path == Path(calibration[0]))
    if model not in scorers or scorers[model].calibration is None:
        raise EvaluateError(f"--model {model!r} has no test predictions or no calibration")
    main = scorers[model]
    head = _point(main, "headline")
    baselines = [m for m in scorers if m.startswith("baseline") and scorers[m].calibration is not None]
    if log:
        log.info(f"test: {len(test)} labelled regions, {len(set(test.record_id.tolist()))} records; scorers "
                 f"{sorted(scorers)}; calibrated {sorted(m for m, s in scorers.items() if s.calibration)}")

    boot = Bootstrap(test.record_id)
    diag_p = Path(diagnostics) if diagnostics else Path(labels).parent / "label_diagnostics.parquet"
    diag = load_diagnostics(diag_p, test) if diag_p.exists() else None
    if diagnostics and diag is None:
        raise EvaluateError(f"{diagnostics}: not found")

    res: dict[str, Any] = {}
    tables: dict[str, list[dict[str, Any]]] = {}
    tables["operating_points"] = operating_points(test, scorers, boot)
    tables["breakdown"] = breakdown(test, scorers, boot, "headline")
    tables["ranking"] = ranking(test, scorers)
    tables["localisation"] = localisation(test, scorers)
    tables["bound_coverage"] = bound_coverage(test, scorers, "headline")
    tables["error_anatomy"] = error_anatomy(test, scorers, "headline", diag["pearson_r"] if diag else None)
    tables["quality"] = quality(test, scorers, "headline", diag) if diag else []

    pages = None
    repairs: list[dict[str, Any]] = []
    if cache and index:
        pages = Pages(Path(cache), Path(index), test, main)
        missing = [i for i in pages.images() if i not in pages.rows]
        if missing:
            raise EvaluateError(f"{index}: {len(missing)} test page(s) not in the index, e.g. {missing[:2]}")
        repairs, res["repair"] = repair_eval(pages, head, log)
        tables["repair"] = repairs
        if runtime_out:
            tables["consistency"], res["consistency"] = consistency(pages, runtime_out)
    led = Path(ledger) if ledger else (Path(cache) / "ledger.jsonl" if cache else None)
    tables["runtime"], _ = runtime_timing(test, led, main, runtime_out)

    # ---- headline numbers and the success criteria (section 1)
    op_rows = {(r["model"], r["units"], r["point"]): r for r in tables["operating_points"]}
    hl = op_rows[(model, "regions", "headline")]
    hl_b = {b: op_rows[(b, "regions", "headline")] for b in baselines}
    worst = {}
    for kind in ("acquisition", "artifact_tag"):
        g = [r for r in tables["breakdown"] if r["model"] == model and r["group_kind"] == kind and r["accepted"]]
        if g:
            w = max(g, key=lambda r: r["far"])
            worst[kind] = {k: w[k] for k in ("group", "n", "accepted", "yield", "far", "far_lo", "far_hi")}
    crit = {
        "1_guarantee_holds": {"met": bool(hl["test_far"] <= head.alpha),
                              "measured": f"test FAR {hl['test_far']:.4f} "
                                          f"(90 % CI {hl['far_lo']:.4f}-{hl['far_hi']:.4f})"
                                          f" at tau {head.tau_mv} mV, alpha {head.alpha}"},
        "2_beats_both_baselines": {"met": bool(hl_b) and all(hl["test_yield"] > r["test_yield"] for r in hl_b.values()),
                                   "measured": f"yield {hl['test_yield']:.4f} vs " + ", ".join(
                                       f"{b} {r['test_yield']:.4f}" for b, r in hl_b.items())},
    }
    if runtime_out:
        rr = [package_check(Path(o)) for o in runtime_out]
        ok = [r for r in rr if r["calibrated"] and r["complete"]]
        crit["3_run_end_to_end_from_bundle"] = {
            "met": bool(ok),
            "measured": "; ".join(f"{r['run']} ({r['bundle']}, {'calibrated' if r['calibrated'] else 'uncalibrated'}): "
                                  f"{r['packaged']}/{r['n_images']} inputs packaged {r['counts']}, "
                                  + ("all package files present" if r["complete"] else
                                     "INCOMPLETE " + str(r["problems"][:3]))
                                  for r in rr) + ". Checked on the machine that built the bundle, not a fresh one.",
            "runs": rr}
    else:
        crit["3_run_end_to_end_from_bundle"] = {"met": None, "measured": "no --runtime-out given"}
    crit["4_regenerated_by_one_command"] = {"met": None, "measured": "compare digest.txt of a clean rerun "
                                                                    "(scripts/evaluate_all.sh)"}

    res.update({
        "evaluator_version": EVALUATOR_VERSION, "model": model,
        "test": {"regions": len(test), "records": int(len(set(test.record_id.tolist()))),
                 "pages": int(len(set(test.image_id.tolist()))), "unlabelable_regions": test.n_unlabelable,
                 "unlabelable_reasons": test.unlabelable_reasons, "bad_share@0.1": float((test.err > 0.1).mean()),
                 "error_median_mv": float(np.median(test.err))},
        "headline": {"model": hl, "baselines": hl_b,
                     "strict": op_rows.get((model, "strict", "headline")), "worst_group": worst},
        "success_criteria": crit,
        "bootstrap": {"draws": N_BOOT, "seed": BOOT_SEED, "interval": "90 %", "unit": "record"},
        "inputs": {"labels": {"path": str(labels), "sha256": _sha(labels)},
                   "diagnostics": {"path": str(diag_p), "sha256": _sha(diag_p)} if diag else None,
                   "predictions": {m: {"path": str(s.path), "sha256": _sha(s.path)} for m, s in scorers.items()},
                   "calibrations": {m: {"path": str(s.calibration_path), "sha256": _sha(s.calibration_path)}
                                    for m, s in scorers.items() if s.calibration_path},
                   "split_hash": test.split_hash, "digitizer_commit": test.digitizer_commit,
                   "cache": cache, "index": index, "runtime_out": runtime_out},
        "missing": [k for k, v in (("quality (no label diagnostics)", diag), ("repair, overlays and consistency "
                                    "(no --cache/--index)", pages)) if v is None],
    })

    out_p.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write_csv(rows, out_p / "tables" / f"{name}.csv")
    examples = pick_examples(pages, head, repairs) if pages else {}
    res["figures"] = figures.make_all(out_p / "figures", tables, test, main, scorers, head, pages, examples)
    from ecgqg.contracts.provenance import current_code_commit

    stable = _clean(res)
    metrics = {**stable, "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "code_commit": current_code_commit(), "seconds": round(time.time() - t_start, 1)}
    (out_p / "metrics.json").write_text(json.dumps(metrics, indent=1, sort_keys=False))
    h = hashlib.sha256(json.dumps(_drop_volatile(stable), sort_keys=True).encode())
    for p in sorted((out_p / "tables").glob("*.csv")):
        h.update(p.name.encode() + p.read_bytes())
    (out_p / "digest.txt").write_text(h.hexdigest() + "\n")
    from ecgqg.eval.report import write_report

    write_report(out_p / "report.md", metrics, tables)
    return metrics


def _drop_volatile(d: dict[str, Any]) -> dict[str, Any]:
    """The digest ignores run times, which change on every run."""
    d = json.loads(json.dumps(d))
    if isinstance(d.get("repair"), dict):
        d["repair"].pop("seconds", None)
    return d


def run(pred: list[str], labels: str, calibration: list[str], out: str, **kw: Any) -> int:
    from ecgqg.build.common import ServiceLog
    from ecgqg.contracts.errors import ContractError

    log = ServiceLog("evaluate")
    try:
        m = evaluate(pred, labels, calibration, out, log=log, **kw)
    except (EvaluateError, ContractError, FileNotFoundError) as exc:
        log.info(f"ERROR: {exc}")
        return 2
    h = m["headline"]["model"]
    log.info(f"{m['model']} headline: test yield {h['test_yield']:.4f}, FAR {h['test_far']:.4f} "
             f"[{h['far_lo']:.4f}, {h['far_hi']:.4f}]; " + ", ".join(
                 f"{b} yield {r['test_yield']:.4f}" for b, r in m["headline"]["baselines"].items()))
    for k, c in m["success_criteria"].items():
        verdict = "met" if c["met"] else ("not met" if c["met"] is False else "n/a")
        log.info(f"criterion {k}: {verdict} - {c['measured']}")
    log.info(f"wrote {out}/metrics.json, tables/, figures/, report.md in {m['seconds']} s")
    return 0
