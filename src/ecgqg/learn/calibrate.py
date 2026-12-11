"""C3 Calibrator: accept thresholds and the error-bound factor from calibration-split scores
(design contract, sections 3 C3, 4.6 and 7).

    ecgqg calibrate --pred predictions/calib_ens_v1.parquet --labels labels.parquet \
                    --splits splits.json [--grid configs/operating_points.yaml] \
                    --out calibration.json [--units regions|strict]

For every operating point (τ, α, δ) of the grid:
  - Learn-then-Test (7.2). The candidate thresholds are the 1st to 100th percentiles of the
    calibration scores u (observed values, ties merged), starting at the first that accepts
    `min_accept` units. Candidate j accepts A_j units (u <= λ_j), B_j of them bad (e > τ), with
    p_j = BinomCDF(B_j; A_j, α). Walking from the strictest candidate, the last one before the
    first p_j > δ is λ̂. When the first already fails, the point is `accept_none` and its
    threshold is -inf (nothing passes u <= -inf).
  - The conformal factor (7.3): q̂ is the ⌈(n + 1)(1 - α_b)⌉-th smallest (e + 0.01) / exp(u). It
    does not depend on τ or α, so every point carries the same q̂.

Units (7.1). `regions` (default): every calibration region with an ok label. `strict`: one region
per record, drawn with the grid's seed. Both are always computed and written to the report;
`--units` chooses which one goes into calibration.json. The report says, per point, whether the
strict threshold is much tighter (it accepts less than 80 % of what the main threshold accepts on
the full calibration set); the design then asks for the strict file to be bundled.

Refused (exit 2, nothing written): predictions or labels made with another split file; a
prediction or label outside the calibration split; predictions and labels from different
digitizer commits; a prediction table holding more than one model; and any calibration region
with an ok label but no score, or a score with no ok label. The calibration must cover the
split exactly, or the guarantee would describe a different population.

Beside calibration.json goes calibration.json.report.json: the inputs and their hashes, the
scorer's report (device class, precision, member checksums), and per point both variants'
search (candidates, A, B, p at λ̂, yield, false-accept rate). C4 reads it to check that the
bundled weights produced the calibrated scores, and to record the device class.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, model_validator

CALIBRATOR_VERSION = "1.0"
LABEL_FLOOR_MV = 0.01
STRICT_MUCH_TIGHTER = 0.80     # strict yield / main yield on the full calibration set below this


class CalibrateError(RuntimeError):
    pass


class GridConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    delta: float
    alpha_bound: float
    min_accept: int
    taus_mv: list[float]
    alphas: list[float]
    headline: dict[str, float]
    strict_seed: int = 0

    @model_validator(mode="after")
    def _check(self) -> GridConfig:
        for name in ("delta", "alpha_bound"):
            if not 0 < getattr(self, name) < 1:
                raise ValueError(f"{name} must lie in (0, 1)")
        if any(not 0 < a < 1 for a in self.alphas) or any(t <= 0 for t in self.taus_mv):
            raise ValueError("alphas must lie in (0, 1) and taus_mv be > 0")
        if self.min_accept < 1:
            raise ValueError("min_accept must be >= 1")
        if set(self.headline) != {"tau_mv", "alpha"}:
            raise ValueError("headline needs exactly tau_mv and alpha")
        if (self.headline["tau_mv"], self.headline["alpha"]) not in self.points():
            raise ValueError("the headline point must be one of the grid's points")
        return self

    def points(self) -> list[tuple[float, float]]:
        return [(t, a) for t in self.taus_mv for a in self.alphas]

    def name(self, tau: float, alpha: float) -> str:
        if (tau, alpha) == (self.headline["tau_mv"], self.headline["alpha"]):
            return "headline"
        return f"tau{tau:.2f}_alpha{alpha:.2f}"


def default_grid_file() -> Path:
    return Path(__file__).resolve().parents[3] / "configs" / "operating_points.yaml"


def load_grid(path: str | Path) -> GridConfig:
    return GridConfig.model_validate(yaml.safe_load(Path(path).read_text()))


# ------------------------------------------------------------------ the statistics
def candidates(u: np.ndarray, min_accept: int) -> np.ndarray:
    """The 1st..100th percentiles of u as observed values, ties merged, finite, and accepting at
    least `min_accept` units. Sorted from the strictest."""
    lam = np.unique(np.quantile(u, np.arange(1, 101) / 100, method="inverted_cdf"))
    lam = lam[np.isfinite(lam)]
    accepted = np.searchsorted(np.sort(u), lam, side="right")
    return lam[accepted >= min_accept]


def learn_then_test(u: np.ndarray, err: np.ndarray, tau: float, alpha: float, delta: float,
                    min_accept: int) -> dict[str, Any]:
    """The fixed-sequence search of section 7.2 for one operating point."""
    from scipy.stats import binom

    lam = candidates(u, min_accept)
    order = np.argsort(u, kind="stable")
    su = u[order]
    cum_bad = np.concatenate([[0], np.cumsum(err[order] > tau)])
    a = np.searchsorted(su, lam, side="right")
    b = cum_bad[a]
    p = binom.cdf(b, a, alpha) if len(lam) else np.empty(0)
    j = -1
    while j + 1 < len(lam) and p[j + 1] <= delta:
        j += 1
    n = len(u)
    if j < 0:
        return {"accept_none": True, "threshold_u": -math.inf, "n": n, "n_candidates": int(len(lam)),
                "passed": 0, "accepted": 0, "bad": 0, "p_value": float(p[0]) if len(p) else None,
                "calib_yield": 0.0, "calib_far": 0.0}
    return {"accept_none": False, "threshold_u": float(lam[j]), "n": n, "n_candidates": int(len(lam)),
            "passed": j + 1, "accepted": int(a[j]), "bad": int(b[j]), "p_value": float(p[j]),
            "p_next": float(p[j + 1]) if j + 1 < len(p) else None,
            "calib_yield": float(a[j] / n), "calib_far": float(b[j] / a[j])}


def conformal_factor(u: np.ndarray, err: np.ndarray, alpha_b: float) -> float:
    """q̂ of section 7.3: the ⌈(n + 1)(1 - α_b)⌉-th smallest (e + 0.01) / exp(u)."""
    s = np.sort((err + LABEL_FLOOR_MV) / np.exp(u))
    k = math.ceil((len(s) + 1) * (1 - alpha_b))
    if k > len(s):
        raise CalibrateError(f"{len(s)} units are too few for a {1 - alpha_b:.0%} error bound")
    return float(s[k - 1])


def strict_units(record_ids: list[str], seed: int) -> np.ndarray:
    """Indices of one unit per record, drawn uniformly with `seed`; records in sorted order."""
    by_record: dict[str, list[int]] = {}
    for i, r in enumerate(record_ids):
        by_record.setdefault(r, []).append(i)
    rng = np.random.default_rng(seed)
    return np.array([rng.choice(by_record[r]) for r in sorted(by_record)], dtype=np.int64)


def calibrate(u: np.ndarray, err: np.ndarray, record_ids: list[str], grid: GridConfig) -> dict[str, Any]:
    """Both variants' search for every point, and each variant's q̂."""
    strict = strict_units(record_ids, grid.strict_seed)
    try:        # too few records for a strict bound does not stop the main calibration
        strict_q: float | None = conformal_factor(u[strict], err[strict], grid.alpha_bound)
    except CalibrateError:
        strict_q = None
    out: dict[str, Any] = {
        "regions": {"n": len(u), "q_hat": conformal_factor(u, err, grid.alpha_bound), "points": {}},
        "strict": {"n": len(strict), "q_hat": strict_q, "points": {}}}
    for tau, alpha in grid.points():
        name = grid.name(tau, alpha)
        main = learn_then_test(u, err, tau, alpha, grid.delta, grid.min_accept)
        st = learn_then_test(u[strict], err[strict], tau, alpha, grid.delta, grid.min_accept)
        # the strict threshold applied to every calibration region, to compare like with like
        st_all = float((u <= st["threshold_u"]).mean())
        st["yield_on_all_regions"] = st_all
        st["far_on_all_regions"] = (float((err[u <= st["threshold_u"]] > tau).mean()) if st_all else 0.0)
        ratio = st_all / main["calib_yield"] if main["calib_yield"] else None
        st["yield_ratio_to_main"] = ratio
        st["much_tighter"] = bool(main["calib_yield"] and ratio is not None and ratio < STRICT_MUCH_TIGHTER)
        out["regions"]["points"][name] = {"tau_mv": tau, "alpha": alpha, **main}
        out["strict"]["points"][name] = {"tau_mv": tau, "alpha": alpha, **st}
    return out


# ------------------------------------------------------------------ inputs
def load_inputs(pred: str | Path, labels: str | Path, splits: str | Path) -> dict[str, Any]:
    """Join the calibration predictions with their labels, refusing anything inconsistent."""
    from ecgqg.contracts import load_labels, load_predictions, load_splits, read_provenance

    split = load_splits(splits)
    pprov, lprov = read_provenance(pred), read_provenance(labels)
    for name, prov in (("predictions", pprov), ("labels", lprov)):
        if prov.split_hash != split.hash:
            raise CalibrateError(f"the {name} were made with split hash {prov.split_hash!r}; "
                                 f"{splits} has {split.hash!r}")
    if pprov.digitizer_commit != lprov.digitizer_commit:
        raise CalibrateError(f"predictions are from digitizer {pprov.digitizer_commit!r}, "
                             f"labels from {lprov.digitizer_commit!r}")
    preds = load_predictions(pred)
    if not preds:
        raise CalibrateError(f"{pred}: no predictions")
    models = {p.model_id for p in preds}
    if len(models) != 1:
        raise CalibrateError(f"{pred}: more than one model ({sorted(models)})")
    if any(p.split != "calib" for p in preds):
        raise CalibrateError(f"{pred}: holds predictions outside the calibration split")
    ok = {}
    for r in load_labels(labels):
        if r.split == "calib" and r.label_status == "ok":
            if split.records.get(r.record_id) != "calib":
                raise CalibrateError(f"label {r.image_id}/{r.region_id}: record {r.record_id} is not "
                                     f"in the calibration split of {splits}")
            ok[(r.image_id, r.region_id)] = r
    keys = [(p.image_id, p.region_id) for p in preds]
    if len(set(keys)) != len(keys):
        raise CalibrateError(f"{pred}: a region is scored twice")
    unlabelled = [k for k in keys if k not in ok]
    unscored = set(ok) - set(keys)
    if unlabelled or unscored:
        raise CalibrateError(f"the predictions do not cover the calibration split exactly: {len(unscored)} "
                             f"labelled region(s) unscored, {len(unlabelled)} score(s) without an ok label "
                             f"(e.g. {sorted(unscored)[:2] or unlabelled[:2]})")
    u = np.array([p.u for p in preds], dtype=np.float64)
    if np.isnan(u).any():
        raise CalibrateError(f"{pred}: NaN score")
    return {"model_id": models.pop(), "u": u,
            "err": np.array([ok[k].error_mv for k in keys], dtype=np.float64),
            "record_ids": [ok[k].record_id for k in keys], "split": split, "provenance": pprov}


def run(pred: str, labels: str, splits: str, out: str, grid: str | None = None, units: str = "regions") -> int:
    from ecgqg.build.common import ServiceLog, write_json
    from ecgqg.contracts import CalibrationFile, OperatingPoint, save_calibration, sha256_file

    log = ServiceLog("calibrate")
    out_p = Path(out)
    grid_path = Path(grid) if grid else default_grid_file()
    try:
        if units not in ("regions", "strict"):
            raise CalibrateError(f"units must be 'regions' or 'strict', not {units!r}")
        g = load_grid(grid_path)
        data = load_inputs(pred, labels, splits)
        if data["provenance"].renderer_version is None:
            raise CalibrateError(f"{pred}: no renderer version in its provenance")
        res = calibrate(data["u"], data["err"], data["record_ids"], g)
        if res[units]["q_hat"] is None:
            raise CalibrateError(f"{res[units]['n']} {units} units are too few for the error bound")
    except (CalibrateError, ValueError, FileNotFoundError) as exc:
        log.info(f"ERROR: {exc}")
        return 2

    chosen = res[units]
    ops = [OperatingPoint(name=name, tau_mv=p["tau_mv"], alpha=p["alpha"], delta=g.delta,
                          threshold_u=p["threshold_u"], q_hat=chosen["q_hat"], accept_none=p["accept_none"],
                          calib_yield=p["calib_yield"], calib_far=p["calib_far"])
           for name, p in chosen["points"].items()]
    prov = data["provenance"]
    cal = CalibrationFile(schema_version="1.0", model_id=data["model_id"], digitizer_commit=prov.digitizer_commit,
                          renderer_version=prov.renderer_version, split_hash=data["split"].hash,
                          n_calib_regions=chosen["n"], operating_points=ops)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    save_calibration(cal, out_p)

    pred_p = Path(pred)
    scorer_rep = pred_p.parent / f"{pred_p.name}.report.json"
    scorer = json.loads(scorer_rep.read_text()) if scorer_rep.exists() else None
    report = {"calibrator_version": CALIBRATOR_VERSION, "units": units, "model_id": data["model_id"],
              "calibration_sha256": sha256_file(out_p),
              "inputs": {"pred": str(pred_p), "pred_sha256": sha256_file(pred_p), "labels": str(labels),
                         "labels_sha256": sha256_file(labels), "splits": str(splits),
                         "split_hash": data["split"].hash, "grid": str(grid_path),
                         "grid_config": g.model_dump(), "code_sha256": sha256_file(__file__)},
              "scorer": None if scorer is None else {
                  "device": scorer.get("device"), "batch": scorer.get("batch"),
                  "scorer_version": scorer.get("scorer_version"), "model_id": scorer.get("model_id"),
                  "split": scorer.get("split"), "members": [m["sha256"] for m in scorer.get("members", [])]},
              "n_records": len(set(data["record_ids"])), **res}
    write_json(out_p.parent / f"{out_p.name}.report.json", report)

    if scorer is None:
        log.info(f"WARNING: no scorer report beside {pred}; C4 will not bundle this calibration")
    for name, p in chosen["points"].items():
        s = res["strict"]["points"][name]
        thr = "accept_none" if p["accept_none"] else f"u <= {p['threshold_u']:.4f}"
        tight = ", MUCH TIGHTER" if s["much_tighter"] else ""
        log.info(f"{name:>18}: {thr}, yield {p['calib_yield']:.3f}, FAR {p['calib_far']:.3f} "
                 f"(strict: yield on all {s['yield_on_all_regions']:.3f}{tight})")
    log.info(f"{data['model_id']}: {chosen['n']} {units} units, q_hat {chosen['q_hat']:.3f} -> {out_p}")
    return 0
