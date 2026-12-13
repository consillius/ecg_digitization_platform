"""Collect and compute the measurements the research paper needs, from stored artifacts only.

Run from the repository root:

    python research_paper/analysis/compute_evidence.py [--root .] [--boot 2000]

Reads the RTX handover (data/rtx/...), the E2 evaluator output (data/eval/...), the Mac
calibration (data/calib_mps/...) and the two calibration files. Trains nothing and runs no
model. Writes research_paper/evidence/*.csv and research_paper/evidence/evidence.json.

What it adds to E2:
  - RQ1: per-member test ranking metrics (mean ± SD over the 5 seeds) and record-level
    bootstrap intervals for every scorer's Spearman and AUROC.
  - RQ2: per-member Learn-then-Test calibration (the calibrator's own algorithm, copied from
    src/ecgqg/learn/calibrate.py) applied to each member's test scores, so gate metrics also
    get mean ± SD over n = 5. The ensemble's thresholds are reproduced as a check.
  - RQ3: validation curves of the members and the ablations.
  - RQ4: record-level bootstrap intervals for the repair shares.
  - RQ5: Mac (MPS) against RTX (CUDA) scores and decisions on the common calibration regions,
    and the digitizer's failure, rotation and timing profile by acquisition type.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import binom, rankdata

HEADLINE = (0.10, 0.10)
MEMBERS = 5


# ------------------------------------------------------------------ calibrator (copied verbatim)
def candidates(u: np.ndarray, min_accept: int) -> np.ndarray:
    lam = np.unique(np.quantile(u, np.arange(1, 101) / 100, method="inverted_cdf"))
    lam = lam[np.isfinite(lam)]
    accepted = np.searchsorted(np.sort(u), lam, side="right")
    return lam[accepted >= min_accept]


def learn_then_test(u, err, tau, alpha, delta, min_accept):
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
        return {"accept_none": True, "threshold_u": -math.inf, "calib_yield": 0.0, "calib_far": 0.0}
    return {"accept_none": False, "threshold_u": float(lam[j]),
            "calib_yield": float(a[j] / n), "calib_far": float(b[j] / a[j])}


# ------------------------------------------------------------------ metrics
def spearman(x, y):
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def auroc(score, positive):
    """AUROC of `score` for the positive class (higher score = more likely positive)."""
    pos = positive.astype(bool)
    n1, n0 = pos.sum(), (~pos).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def gate(u, err, thr, tau):
    acc = u <= thr
    n_acc = int(acc.sum())
    return {"yield": float(acc.mean()), "far": float((err[acc] > tau).mean()) if n_acc else 0.0,
            "accepted": n_acc}


class RecordBootstrap:
    """Resamples whole records with replacement; leads of one record stay together."""

    def __init__(self, records: np.ndarray, n_boot: int, seed: int = 20261212):
        codes, self.inv = np.unique(records, return_inverse=True)
        self.n_rec = len(codes)
        self.rows_of = [np.flatnonzero(self.inv == k) for k in range(self.n_rec)]
        rng = np.random.default_rng(seed)
        self.draws = rng.integers(0, self.n_rec, size=(n_boot, self.n_rec))

    def indices(self, b):
        return np.concatenate([self.rows_of[k] for k in self.draws[b]])

    def interval(self, fn, level=0.90):
        vals = np.array([fn(self.indices(b)) for b in range(len(self.draws))])
        vals = vals[np.isfinite(vals)]
        lo, hi = np.quantile(vals, [(1 - level) / 2, 1 - (1 - level) / 2])
        return float(lo), float(hi)


def mean_sd(values):
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)), "n": int(len(v)),
            "min": float(v.min()), "max": float(v.max())}


# ------------------------------------------------------------------ loading
def load_scores(path: Path, members: bool = False) -> pd.DataFrame:
    d = pd.read_parquet(path)
    cols = ["image_id", "region_id", "u"]
    out = d[cols].copy()
    if members:
        m = np.vstack(d["members"].to_numpy())
        for k in range(m.shape[1]):
            out[f"m{k}"] = m[:, k]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    root = Path(args.root)
    rtx = root / "data/rtx/data/build"
    out_dir = root / "research_paper/evidence"
    out_dir.mkdir(parents=True, exist_ok=True)
    grid = yaml.safe_load((root / "configs/operating_points.yaml").read_text())
    delta, min_accept = grid["delta"], grid["min_accept"]
    points = [(t, a) for t in grid["taus_mv"] for a in grid["alphas"]]
    ev: dict = {"generated_from": "stored artifacts only; see compute_evidence.py",
                "bootstrap": {"unit": "record", "draws": args.boot, "level": 0.90}}

    labels = pd.read_parquet(rtx / "labels.parquet",
                             columns=["image_id", "region_id", "record_id", "split", "lead",
                                      "acquisition", "error_mv", "label_status"])
    labels = labels[labels.label_status == "ok"]
    index = pd.read_parquet(rtx / "index.parquet")

    def joined(split: str, pred: Path, members=False) -> pd.DataFrame:
        s = load_scores(pred, members)
        lab = labels[labels.split == split]
        d = lab.merge(s, on=["image_id", "region_id"], how="inner", validate="one_to_one")
        assert len(d) == len(lab) == len(s), (split, pred, len(d), len(lab), len(s))
        return d.reset_index(drop=True)

    test = joined("test", rtx / "predictions/test_ens_v1.parquet", members=True)
    calib = joined("calib", rtx / "predictions/calib_ens_v1.parquet", members=True)
    err_t, err_c = test.error_mv.to_numpy(), calib.error_mv.to_numpy()
    mem = [f"m{k}" for k in range(MEMBERS)]

    # the ensemble score is the mean of the members' scores
    ev["check_ensemble_is_member_mean_max_abs_diff"] = float(
        np.abs(test[mem].mean(axis=1) - test.u).max())

    scorers = {"ens_v1": test.u.to_numpy()}
    for name, rel in [("abl_image_only", "predictions/test_abl_image_only.parquet"),
                      ("abl_no_grid", "predictions/test_abl_no_grid.parquet"),
                      ("baseline1", "baselines/test_baseline1.parquet"),
                      ("baseline2", "baselines/test_baseline2.parquet")]:
        scorers[name] = test[["image_id", "region_id"]].merge(
            load_scores(rtx / rel), on=["image_id", "region_id"], how="left").u.to_numpy()
    for k in range(MEMBERS):
        scorers[f"member{k}"] = test[f"m{k}"].to_numpy()

    boot = RecordBootstrap(test.record_id.to_numpy(), args.boot)

    # ---------------------------------------------------------------- RQ1 ranking
    taus_auc = [0.05, 0.10, 0.20]
    rows = []
    for name, u in scorers.items():
        r = {"scorer": name, "regions": len(u), "spearman": spearman(u, err_t)}
        for t in taus_auc:
            r[f"auroc_{t:.2f}"] = auroc(u, err_t > t)
        if not name.startswith("member"):
            r["spearman_lo"], r["spearman_hi"] = boot.interval(lambda i: spearman(u[i], err_t[i]))
            r["auroc_0.10_lo"], r["auroc_0.10_hi"] = boot.interval(lambda i: auroc(u[i], err_t[i] > 0.10))
        rows.append(r)
    ranking = pd.DataFrame(rows)
    ranking.to_csv(out_dir / "rq1_ranking_test.csv", index=False)
    mr = ranking[ranking.scorer.str.startswith("member")]
    ev["rq1_members_test"] = {c: mean_sd(mr[c]) for c in ["spearman"] + [f"auroc_{t:.2f}" for t in taus_auc]}

    # validation: best epoch of each seed
    val_rows = []
    for k in range(MEMBERS):
        m = pd.read_csv(root / f"data/rtx/runs/ens_v1/seed{k}/metrics_epochs.csv")
        best = m.loc[m.val_spearman.idxmax()]
        val_rows.append({"seed": k, "best_epoch": int(best.epoch), "epochs_run": len(m),
                         "val_spearman": best.val_spearman, "val_auroc_0.10": best["val_auroc@0.1"],
                         "val_hit_0.10": best["val_hit@0.1"],
                         "train_minutes": float(m.elapsed_s.iloc[-1] / 60)})
    val = pd.DataFrame(val_rows)
    val.to_csv(out_dir / "rq1_members_validation.csv", index=False)
    ev["rq1_members_validation"] = {c: mean_sd(val[c]) for c in
                                    ["val_spearman", "val_auroc_0.10", "val_hit_0.10", "best_epoch"]}

    # validation curves (members and ablations), for the learning-curve figure
    curves = []
    for run in [f"ens_v1/seed{k}" for k in range(MEMBERS)] + ["abl_image_only/seed0", "abl_no_grid/seed0"]:
        m = pd.read_csv(root / f"data/rtx/runs/{run}/metrics_epochs.csv")
        for _, r in m.iterrows():
            curves.append({"run": run, "epoch": int(r.epoch) + 1, "train_loss": r.train_loss,
                           "val_spearman": r.val_spearman, "val_auroc_0.10": r["val_auroc@0.1"]})
    pd.DataFrame(curves).to_csv(out_dir / "rq1_rq3_validation_curves.csv", index=False)

    # ---------------------------------------------------------------- RQ2 per-member gate
    # reproduce the ensemble's calibration first
    cal_file = json.loads((root / "data/calibration/cuda/calibration.json").read_text())
    stored = {(p["tau_mv"], p["alpha"]): p["threshold_u"] for p in cal_file["operating_points"]}
    repro = {f"{t:.2f}/{a:.2f}": learn_then_test(calib.u.to_numpy(), err_c, t, a, delta, min_accept)["threshold_u"]
             for t, a in points}
    ev["check_ensemble_thresholds_reproduced"] = all(
        abs(repro[f"{t:.2f}/{a:.2f}"] - stored[(t, a)]) < 1e-9 for t, a in points)

    gate_rows = []
    for who in ["ens_v1"] + mem:
        u_c = calib.u.to_numpy() if who == "ens_v1" else calib[who].to_numpy()
        u_t = test.u.to_numpy() if who == "ens_v1" else test[who].to_numpy()
        for t, a in points:
            c = learn_then_test(u_c, err_c, t, a, delta, min_accept)
            g = gate(u_t, err_t, c["threshold_u"], t)
            gate_rows.append({"scorer": who if who == "ens_v1" else f"member{who[1:]}", "tau_mv": t,
                              "alpha": a, "threshold_u": c["threshold_u"], "calib_yield": c["calib_yield"],
                              "calib_far": c["calib_far"], "test_yield": g["yield"], "test_far": g["far"],
                              "far_le_alpha": g["far"] <= a})
    gates = pd.DataFrame(gate_rows)
    gates.to_csv(out_dir / "rq2_gate_members_and_ensemble.csv", index=False)
    ms = gates[gates.scorer.str.startswith("member")]
    ev["rq2_members_gate"] = {}
    for (t, a), g in ms.groupby(["tau_mv", "alpha"]):
        ev["rq2_members_gate"][f"tau{t:.2f}_alpha{a:.2f}"] = {
            "test_yield": mean_sd(g.test_yield), "test_far": mean_sd(g.test_far),
            "all_far_le_alpha": bool(g.far_le_alpha.all())}

    # ---------------------------------------------------------------- RQ4 repair intervals
    rep = pd.read_csv(root / "data/eval/results/tables/repair.csv")
    rep["le_tau"] = rep.rebuilt_error_mv <= HEADLINE[0]
    rep["improved"] = rep.rebuilt_error_mv < rep.digitizer_error_mv
    rep["bound_holds"] = rep.rebuilt_error_mv <= rep.bound_mv
    ev["rq4_repair"] = {}
    for name, sub in [("rebuildable", rep), ("applied", rep[rep.applied]), ("not_applied", rep[~rep.applied])]:
        sub = sub.reset_index(drop=True)
        rb = RecordBootstrap(sub.record_id.to_numpy(), args.boot)
        entry = {"n": int(len(sub)), "records": int(sub.record_id.nunique())}
        for col in ["le_tau", "improved", "bound_holds"]:
            x = sub[col].to_numpy(dtype=float)
            entry[col] = float(x.mean())
            entry[f"{col}_ci90"] = rb.interval(lambda i: x[i].mean())
        entry["median_digitizer_error_mv"] = float(sub.digitizer_error_mv.median())
        entry["median_rebuilt_error_mv"] = float(sub.rebuilt_error_mv.median())
        entry["by_lead"] = sub.lead.value_counts().to_dict()
        ev["rq4_repair"][name] = entry
    ev["rq4_repair"]["accepted_far_reference"] = float(
        gates[(gates.scorer == "ens_v1") & (gates.tau_mv == 0.10) & (gates.alpha == 0.10)].test_far.iloc[0])

    # ---------------------------------------------------------------- RQ5 Mac against RTX
    mac_cal = json.loads((root / "data/calib_mps/calibration/calibration.json").read_text())
    rows = []
    for p in cal_file["operating_points"]:
        q = next(x for x in mac_cal["operating_points"] if x["name"] == p["name"])
        rows.append({"point": p["name"], "tau_mv": p["tau_mv"], "alpha": p["alpha"],
                     "rtx_threshold_u": p["threshold_u"], "mac_threshold_u": q["threshold_u"],
                     "rtx_calib_yield": p["calib_yield"], "mac_calib_yield": q["calib_yield"],
                     "rtx_calib_far": p["calib_far"], "mac_calib_far": q["calib_far"],
                     "rtx_q_hat": p["q_hat"], "mac_q_hat": q["q_hat"]})
    pd.DataFrame(rows).to_csv(out_dir / "rq5_mac_vs_rtx_calibration.csv", index=False)
    ev["rq5_calibration_n"] = {"rtx_regions": cal_file["n_calib_regions"],
                               "mac_regions": mac_cal.get("n_calib_regions")}

    mac_s = load_scores(root / "data/calib_mps/predictions/calib_ens_v1.parquet")
    mac_l = pd.read_parquet(root / "data/calib_mps/labels.parquet",
                            columns=["image_id", "region_id", "error_mv", "label_status"])
    mac = mac_l[mac_l.label_status == "ok"].merge(mac_s, on=["image_id", "region_id"])
    both = mac.merge(calib[["image_id", "region_id", "u", "error_mv"]], on=["image_id", "region_id"],
                     suffixes=("_mac", "_rtx"))
    thr_rtx = stored[HEADLINE]
    thr_mac = next(x["threshold_u"] for x in mac_cal["operating_points"] if x["name"] == "headline")
    acc_rtx, acc_mac = both.u_rtx <= thr_rtx, both.u_mac <= thr_mac
    du = (both.u_mac - both.u_rtx).abs()
    de = (both.error_mv_mac - both.error_mv_rtx).abs()
    ev["rq5_common_regions"] = {
        "regions": int(len(both)), "pages": int(both.image_id.nunique()),
        "score_spearman": spearman(both.u_mac, both.u_rtx),
        "score_abs_diff_median": float(du.median()), "score_abs_diff_p99": float(du.quantile(0.99)),
        "label_error_abs_diff_median_mv": float(de.median()),
        "label_error_abs_diff_p99_mv": float(de.quantile(0.99)),
        "headline_decision_agreement": float((acc_rtx == acc_mac).mean()),
        "headline_decisions_differ": int((acc_rtx != acc_mac).sum()),
        "accepted_rtx_only": int((acc_rtx & ~acc_mac).sum()),
        "accepted_mac_only": int((acc_mac & ~acc_rtx).sum()),
        "mac_far_on_common": float((both.error_mv_mac[acc_mac] > 0.10).mean()),
        "rtx_far_on_common": float((both.error_mv_rtx[acc_rtx] > 0.10).mean()),
    }
    both[["image_id", "region_id", "u_rtx", "u_mac", "error_mv_rtx", "error_mv_mac"]].to_csv(
        out_dir / "rq5_mac_vs_rtx_scores.csv", index=False)

    # ---------------------------------------------------------------- RQ5 stress: digitizer profile
    led = [json.loads(line) for line in (rtx / "cache/ledger.jsonl").read_text().splitlines()]
    img = pd.DataFrame([x for x in led if x.get("kind") == "image"])
    img = img.merge(index[["image_id", "acquisition", "variant", "artifact_tags", "source", "width", "height"]],
                    on="image_id", how="left")
    img["failed"] = img.status != "done"
    img["rotated"] = img.orientation_deg.fillna(0).astype(float) != 0
    img["tags"] = img.artifact_tags.apply(lambda v: ",".join(v) if len(v) else "(none)")
    prof = img.groupby("acquisition").agg(pages=("image_id", "size"), failed=("failed", "sum"),
                                          rotated=("rotated", "sum"),
                                          median_s=("seconds", "median"),
                                          p90_s=("seconds", lambda s: s.quantile(0.9))).reset_index()
    prof["failure_rate"] = prof.failed / prof.pages
    prof.to_csv(out_dir / "rq5_digitizer_by_acquisition.csv", index=False)
    prof_t = img.groupby("tags").agg(pages=("image_id", "size"), failed=("failed", "sum"),
                                     rotated=("rotated", "sum"),
                                     median_s=("seconds", "median")).reset_index()
    prof_t["failure_rate"] = prof_t.failed / prof_t.pages
    prof_t.to_csv(out_dir / "rq5_digitizer_by_artifact.csv", index=False)
    ev["rq5_digitizer"] = {
        "pages": int(len(img)), "failed": int(img.failed.sum()),
        "failure_reasons": img[img.failed].reason.value_counts().to_dict(),
        "rotated_pages": int(img.rotated.sum()),
        "rotated_failed": int((img.rotated & img.failed).sum()),
        "seconds_median": float(img.seconds.median()), "seconds_p90": float(img.seconds.quantile(0.9)),
        "seconds_max": float(img.seconds.max()),
    }

    # breakdown with pre-gate bad share, from E2 (already record-bootstrapped)
    ev["rq5_breakdown_source"] = "data/eval/results/tables/breakdown.csv"

    (out_dir / "evidence.json").write_text(json.dumps(ev, indent=1, default=float))
    print(json.dumps(ev, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
