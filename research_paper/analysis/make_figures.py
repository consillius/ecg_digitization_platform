"""Vector figures for the paper's Results, from stored evidence only.

Run from the repository root after compute_evidence.py:

    python research_paper/analysis/make_figures.py [--root .]

Writes research_paper/figures/<name>.pdf (and .svg). Every figure reads either the E2 output
(data/eval/results/tables) or research_paper/evidence. Colours follow one entity each, in every
figure; the palette was checked with the dataviz validator (all-pairs for the 3-slot sets,
adjacent for the 5-slot set). Direct labels and marker shapes carry identity as well as hue.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# entity -> colour (fixed across all figures)
C = {"ens_v1": "#257de0", "baseline1": "#f47230", "baseline2": "#00b894",
     "abl_image_only": "#f2a600", "abl_no_grid": "#ee7fac", "rtx": "#008a17", "mac": "#6a4ce2"}
NAME = {"ens_v1": "Inspector (5-member ensemble)", "members": "Single member (mean ± SD, n = 5)",
        "abl_no_grid": "Ablation: no grid channels", "abl_image_only": "Ablation: image only",
        "baseline1": "B1: digitizer internals (LightGBM)", "baseline2": "B2: render-and-compare"}
MARK = {"ens_v1": "o", "baseline1": "s", "baseline2": "^", "abl_image_only": "D", "abl_no_grid": "v"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COL1, COL2 = 3.5, 7.16   # IEEE single and double column widths, inches

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.5,
    "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})


def save(fig, out: Path, name: str) -> None:
    for ext in ("pdf", "svg"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    root = Path(ap.parse_args().root)
    tables = root / "data/eval/results/tables"
    evd = root / "research_paper/evidence"
    out = root / "research_paper/figures"
    out.mkdir(parents=True, exist_ok=True)
    ev = json.loads((evd / "evidence.json").read_text())

    # ------------------------------------------------------------ F1 ranking (RQ1, RQ3)
    rk = pd.read_csv(evd / "rq1_ranking_test.csv").set_index("scorer")
    mem = ev["rq1_members_test"]
    order = ["ens_v1", "members", "abl_no_grid", "abl_image_only", "baseline1", "baseline2"]
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 1.9), sharey=True)
    for ax, (metric, lo, hi, mkey, title, xlim) in zip(axes, [
            ("spearman", "spearman_lo", "spearman_hi", "spearman", "Spearman ρ, predicted vs true error", (-0.2, 1.06)),
            ("auroc_0.10", "auroc_0.10_lo", "auroc_0.10_hi", "auroc_0.10", "AUROC for error > 0.1 mV", (0.45, 1.02))]):
        for y, s in enumerate(order[::-1]):
            if s == "members":
                m, sd = mem[mkey]["mean"], mem[mkey]["sd"]
                ax.errorbar(m, y, xerr=sd, fmt="o", ms=5, mfc="white", mec=C["ens_v1"], ecolor=C["ens_v1"],
                            elinewidth=1.2, capsize=2)
                ax.annotate(f"{m:.3f} ± {sd:.4f}", (m, y), xytext=(-6, 0), textcoords="offset points",
                            ha="right", va="center", fontsize=6.5, color=INK2)
                continue
            v = rk.loc[s, metric]
            ax.errorbar(v, y, xerr=[[v - rk.loc[s, lo]], [rk.loc[s, hi] - v]], fmt=MARK[s], ms=5,
                        color=C[s], elinewidth=1.2, capsize=2)
            ax.annotate(f"{v:.3f}", (v, y), xytext=(-6 if v > 0.6 else 6, 0), textcoords="offset points",
                        ha="right" if v > 0.6 else "left", va="center", fontsize=6.5, color=INK2)
        ax.set_xlim(*xlim)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(order)), [NAME[s] for s in order[::-1]])
    fig.text(0.0, -0.06, "Test split, 30,864 lead regions, 297 records. Bars: 90 % record-level bootstrap "
             "interval (2,000 draws); single member: mean ± SD over 5 seeds.", fontsize=6.3, color=INK2)
    save(fig, out, "fig_rq1_ranking")

    # ------------------------------------------------------------ F2 learning curves (RQ1, RQ3)
    cv = pd.read_csv(evd / "rq1_rq3_validation_curves.csv")
    fig, ax = plt.subplots(figsize=(COL1, 2.1))
    for k in range(5):
        d = cv[cv.run == f"ens_v1/seed{k}"]
        ax.plot(d.epoch, d.val_spearman, color=C["ens_v1"], lw=1.0, alpha=0.75,
                label="Members, seeds 0–4 (12 epochs)" if k == 0 else None)
    for run, key, lab in [("abl_no_grid/seed0", "abl_no_grid", "No grid (6 epochs)"),
                          ("abl_image_only/seed0", "abl_image_only", "Image only (6 epochs)")]:
        d = cv[cv.run == run]
        ax.plot(d.epoch, d.val_spearman, color=C[key], lw=1.5, marker=MARK[key], ms=3.5, label=lab)
    ax.set_xlabel("Epoch (150,000 regions each)")
    ax.set_ylabel("Validation Spearman ρ")
    ax.set_ylim(0.93, 0.99)
    ax.set_xticks(range(1, 13))
    ax.legend(frameon=False, loc="lower right")
    save(fig, out, "fig_rq1_rq3_learning_curves")

    # ------------------------------------------------------------ F3 yield across operating points (RQ2)
    op = pd.read_csv(tables / "operating_points.csv")
    op = op[(op.units == "regions") & op.tau_mv.isin([0.05, 0.10, 0.20]) & op.alpha.isin([0.05, 0.10, 0.20])]
    fig, axes = plt.subplots(1, 3, figsize=(COL2, 1.9), sharey=True)
    for ax, tau in zip(axes, [0.05, 0.10, 0.20]):
        for s in ["ens_v1", "abl_image_only", "baseline1", "baseline2"]:
            d = op[(op.model == s) & (op.tau_mv == tau)].sort_values("alpha")
            ax.plot(d.alpha, d.test_yield, color=C[s], marker=MARK[s], ms=4, lw=1.5,
                    label=NAME[s] if tau == 0.05 else None)
            ax.fill_between(d.alpha, d.yield_lo, d.yield_hi, color=C[s], alpha=0.15, lw=0)
        bad = op[(op.model == "ens_v1") & (op.tau_mv == tau)].test_bad_share.iloc[0]
        ax.set_title(f"τ = {tau:.2f} mV ({bad:.0%} above τ)", loc="left")
        ax.set_xticks([0.05, 0.10, 0.20], ["0.05", "0.10", "0.20"])
        ax.set_xlabel("Target false-accept rate α")
        ax.set_ylim(-0.03, 1.03)
    axes[0].set_ylabel("Test yield (share accepted)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.13))
    save(fig, out, "fig_rq2_yield_sweep")

    # ------------------------------------------------------------ F4 guarantee validity (RQ2)
    gm = pd.read_csv(evd / "rq2_gate_members_and_ensemble.csv")
    e = op[op.model == "ens_v1"].copy()
    fig, ax = plt.subplots(figsize=(COL1, 2.4))
    ax.plot([0, 0.22], [0, 0.22], color=INK2, lw=1, ls="--")
    ax.annotate("realised = target", (0.205, 0.212), fontsize=6.3, color=INK2, ha="right", rotation=38)
    taus = {0.05: "o", 0.10: "s", 0.20: "^"}
    for tau, mk in taus.items():
        d = e[e.tau_mv == tau]
        jitter = {0.05: -0.006, 0.10: 0.0, 0.20: 0.006}[tau]
        ax.errorbar(d.alpha + jitter, d.test_far, yerr=[d.test_far - d.far_lo, d.far_hi - d.test_far],
                    fmt=mk, ms=4.5, color=C["ens_v1"], mfc="white" if tau == 0.20 else C["ens_v1"],
                    elinewidth=1.1, capsize=2, label=f"Ensemble, τ = {tau:.2f} mV")
        g = gm[(gm.scorer.str.startswith("member")) & (gm.tau_mv == tau)]
        for a, gg in g.groupby("alpha"):
            ax.plot([a + jitter + 0.0035] * 2, [gg.test_far.min(), gg.test_far.max()], color=INK2, lw=2.2,
                    solid_capstyle="butt")
    ax.plot([], [], color=INK2, lw=2.2, label="Range of the 5 single members")
    ax.set_xlim(0.03, 0.22)
    ax.set_ylim(0, 0.22)
    ax.set_xticks([0.05, 0.10, 0.20])
    ax.set_xlabel("Target false-accept rate α")
    ax.set_ylabel("Realised false-accept rate on test")
    ax.legend(frameon=False, loc="upper left")
    save(fig, out, "fig_rq2_far_validity")

    # ------------------------------------------------------------ F5 predicted vs true error (RQ1/RQ2)
    labels = pd.read_parquet(root / "data/rtx/data/build/labels.parquet",
                             columns=["image_id", "region_id", "split", "error_mv", "label_status"])
    labels = labels[(labels.split == "test") & (labels.label_status == "ok")]
    pr = pd.read_parquet(root / "data/rtx/data/build/predictions/test_ens_v1.parquet", columns=["image_id", "region_id", "u"])
    d = labels.merge(pr, on=["image_id", "region_id"])
    cal = json.loads((root / "data/calibration/cuda/calibration.json").read_text())
    thr = next(p["threshold_u"] for p in cal["operating_points"] if p["name"] == "headline")
    fig, ax = plt.subplots(figsize=(COL1, 2.5))
    hb = ax.hexbin(d.u, np.log(d.error_mv + 0.01), gridsize=55, bins="log", cmap="Blues", mincnt=1, linewidths=0)
    ax.axvline(thr, color=INK, lw=1)
    ax.axhline(np.log(0.1 + 0.01), color=INK2, lw=1, ls="--")
    ax.annotate("accept  ←  threshold λ̂", (thr, ax.get_ylim()[1]), xytext=(-3, -10), textcoords="offset points",
                ha="right", fontsize=6.3)
    ax.annotate("true error = 0.1 mV", (ax.get_xlim()[1], np.log(0.11)), xytext=(-3, 3),
                textcoords="offset points", ha="right", fontsize=6.3, color=INK2)
    ax.set_xlabel("Predicted score u (ensemble)")
    ax.set_ylabel("True error, ln(e + 0.01 mV)")
    ax.grid(False)
    cb = fig.colorbar(hb, ax=ax, pad=0.02)
    cb.set_label("Regions per cell", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    save(fig, out, "fig_rq1_pred_vs_true")

    # ------------------------------------------------------------ F6 repair (RQ4)
    rp = pd.read_csv(tables / "repair.csv")
    fig, ax = plt.subplots(figsize=(COL1, 2.5))
    lim = (0, max(rp.digitizer_error_mv.max(), rp.rebuilt_error_mv.max()) * 1.03)
    lim = (0, min(lim[1], 0.45))
    ax.plot(lim, lim, color=INK2, lw=1, ls="--")
    ax.axhline(0.1, color=INK2, lw=0.8, ls=":")
    na, ap_ = rp[~rp.applied], rp[rp.applied]
    ax.scatter(na.digitizer_error_mv, na.rebuilt_error_mv, s=10, marker="o", facecolors="none",
               edgecolors="#8c8c8c", linewidths=0.8, label=f"Rebuildable, not applied (bound > τ), n = {len(na)}")
    ax.scatter(ap_.digitizer_error_mv, ap_.rebuilt_error_mv, s=16, marker="o", color=C["ens_v1"],
               edgecolors="white", linewidths=0.5, label=f"Applied (bound ≤ τ), n = {len(ap_)}")
    ax.annotate("below the diagonal:\nrebuilt lead is better", (lim[1] * 0.98, lim[1] * 0.62), ha="right",
                fontsize=6.2, color=INK2)
    ax.annotate("τ = 0.1 mV", (lim[1] * 0.02, 0.103), fontsize=6.3, color=INK2)
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_xlabel("Digitizer's error of the flagged lead (mV)")
    ax.set_ylabel("Error of the rebuilt lead (mV)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=6.2)
    save(fig, out, "fig_rq4_repair")

    # ------------------------------------------------------------ F7 breakdown (RQ5 degradation)
    bd = pd.read_csv(tables / "breakdown.csv")
    model = "ens_v1" if (bd.model == "ens_v1").any() else bd.model.iloc[0]
    bd = bd[(bd.model == model) & (bd.point == "headline")]
    acq = bd[bd.group_kind == "acquisition"].sort_values("bad_share")
    art = bd[bd.group_kind == "artifact_tag"].sort_values("bad_share")
    rows = pd.concat([acq.assign(lbl=lambda x: "acquisition: " + x.group),
                      art.assign(lbl=lambda x: "artifact: " + x.group)])
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.6), sharey=True)
    y = np.arange(len(rows))[::-1]
    ax = axes[0]
    ax.scatter(rows.bad_share, y, marker="|", s=60, color=INK2, label="Bad share before gating", zorder=3)
    ax.errorbar(rows.far, y, xerr=[rows.far - rows.far_lo, rows.far_hi - rows.far], fmt="o", ms=4,
                color=C["ens_v1"], elinewidth=1.1, capsize=2, label="False-accept rate after gating")
    ax.axvline(0.10, color=INK, lw=1, ls="--")
    ax.annotate("α = 0.10", (0.10, y.max() + 0.6), xytext=(3, 0), textcoords="offset points", fontsize=6.3)
    ax.set_xlabel("Share of regions with error > 0.1 mV")
    ax.set_title("False-accept rate by subgroup", loc="left")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=6.2)
    ax.set_yticks(y, [f"{l}  (n = {n:,})" for l, n in zip(rows.lbl, rows.n)])
    ax.grid(axis="y", visible=False)
    ax = axes[1]
    ax.errorbar(rows["yield"], y, xerr=[rows["yield"] - rows.yield_lo, rows.yield_hi - rows["yield"]],
                fmt="o", ms=4, color=C["ens_v1"], elinewidth=1.1, capsize=2)
    for v, h, yy in zip(rows["yield"], rows.yield_hi, y):
        ax.annotate(f"{v:.2f}", (h, yy), xytext=(4, 0), textcoords="offset points", va="center",
                    fontsize=6.2, color=INK2)
    ax.set_xlim(0.7, 1.03)
    ax.set_xlabel("Yield (share accepted)")
    ax.set_title("Yield by subgroup", loc="left")
    ax.grid(axis="y", visible=False)
    save(fig, out, "fig_rq5_breakdown")

    # ------------------------------------------------------------ F8 Mac vs RTX (RQ5 transfer)
    mr = pd.read_csv(evd / "rq5_mac_vs_rtx_calibration.csv")
    sc = pd.read_csv(evd / "rq5_mac_vs_rtx_scores.csv")
    cr = ev["rq5_common_regions"]
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.4))
    ax = axes[0]
    pts = mr[mr.rtx_threshold_u < 0]
    lo_, hi_ = pts[["rtx_threshold_u", "mac_threshold_u"]].min().min() - 0.1, pts[["rtx_threshold_u", "mac_threshold_u"]].max().max() + 0.1
    ax.plot([lo_, hi_], [lo_, hi_], color=INK2, lw=1, ls="--")
    ax.scatter(pts.rtx_threshold_u, pts.mac_threshold_u, s=22, color=C["mac"], zorder=3)
    for _, r in pts.iterrows():
        lab = "headline" if r.point == "headline" else f"τ{r.tau_mv:.2f}/α{r.alpha:.2f}"
        ax.annotate(lab, (r.rtx_threshold_u, r.mac_threshold_u), xytext=(4, -3), textcoords="offset points",
                    fontsize=5.8, color=INK2)
    ax.set_xlabel("Threshold λ̂, RTX 5090 calibration (CUDA)")
    ax.set_ylabel("Threshold λ̂, Mac calibration (MPS)")
    ax.set_title("Thresholds of the 7 non-trivial operating points", loc="left")
    ax = axes[1]
    hb = ax.hexbin(sc.u_rtx, sc.u_mac, gridsize=45, bins="log", cmap="Purples", mincnt=1, linewidths=0)
    ax.plot([sc.u_rtx.min(), sc.u_rtx.max()], [sc.u_rtx.min(), sc.u_rtx.max()], color=INK2, lw=0.8, ls="--")
    ax.set_xlabel("Score u, RTX digitizer + scorer")
    ax.set_ylabel("Score u, Mac digitizer + scorer")
    ax.set_title(f"Same {cr['regions']:,} regions: ρ = {cr['score_spearman']:.4f}, "
                 f"{cr['headline_decision_agreement']:.1%} same decision", loc="left")
    ax.grid(False)
    cb = fig.colorbar(hb, ax=ax, pad=0.02)
    cb.set_label("Regions per cell", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    save(fig, out, "fig_rq5_device_transfer")

    # ------------------------------------------------------------ F9 digitizer under stress (RQ5)
    da = pd.read_csv(evd / "rq5_digitizer_by_artifact.csv").sort_values("median_s")
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.2), sharey=True)
    y = np.arange(len(da))
    axes[0].barh(y, da.failure_rate * 100, height=0.55, color=C["ens_v1"])
    for v, f, n, yy in zip(da.failure_rate * 100, da.failed, da.pages, y):
        axes[0].annotate(f"{f}/{n:,}", (v, yy), xytext=(3, 0), textcoords="offset points", va="center",
                         fontsize=6.2, color=INK2)
    axes[0].set_xlabel("Pages the digitizer could not read (NO_LAYOUT), %")
    axes[0].set_xlim(0, 12)
    axes[0].set_yticks(y, da.tags.str.replace(",", " + "))
    axes[0].grid(axis="y", visible=False)
    axes[1].barh(y, da.median_s, height=0.55, color=C["ens_v1"])
    for v, r, n, yy in zip(da.median_s, da.rotated, da.pages, y):
        axes[1].annotate(f"{v:.2f} s" + (f"; {r} turned 180°" if r else ""), (v, yy), xytext=(3, 0),
                         textcoords="offset points", va="center", fontsize=6.2, color=INK2)
    axes[1].set_xlim(0, 4.2)
    axes[1].set_xlabel("Median digitizer time per page, RTX 5090 (s)")
    axes[1].grid(axis="y", visible=False)
    save(fig, out, "fig_rq5_digitizer_stress")

    print("figures:", sorted(p.name for p in out.glob("*.pdf")))


if __name__ == "__main__":
    main()
