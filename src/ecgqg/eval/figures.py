"""E2 figure scripts: the six figures of section 8.2, drawn from the evaluator's tables.

Colours: the learned inspector, baseline 1 and baseline 2 take the first three categorical slots
(blue, orange, aqua; validated all-pairs for colour-vision deficiency). Every line or bar group
is also named in a legend or a direct label, and every figure's numbers are in results/tables, so
colour is never the only key. Ordered tolerances use one blue ramp, light to dark.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

SLOT = {"model": "#257de0", "baseline1": "#f47230", "baseline2": "#00b894"}
OTHER = "#9c9c9c"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
RAMP = ["#b6d5f8", "#84b9f3", "#519ced", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
MARK = {"model": "o", "baseline1": "s", "baseline2": "^"}
NAMES = {"baseline1": "Baseline 1 (digitizer internals)", "baseline2": "Baseline 2 (render and compare)",
         "abl_image_only": "Ablation: image only", "abl_no_grid": "Ablation: no grid channel"}


def _plt():  # type: ignore[no-untyped-def]
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                         "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                         "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 150,
                         "svg.hashsalt": "ecgqg", "path.simplify": True})
    return plt


def _save(fig: Any, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", metadata={"Software": None}, facecolor="white")
    import matplotlib.pyplot as plt

    plt.close(fig)
    return path.name


def _name(mid: str, main: str) -> str:
    if mid == main:
        return f"Learned inspector ({mid})"
    if mid == f"{main}_m0":
        return "Single member (seed 0)"
    return NAMES.get(mid, mid)


def _role(mid: str, main: str) -> str:
    return "model" if mid == main else (mid if mid in SLOT else "other")


def fig1_yield_vs_tau(op_rows: list[dict[str, Any]], main: str, path: Path, alpha: float = 0.10) -> str:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for mid in (main, "baseline1", "baseline2"):
        rs = sorted((r for r in op_rows if r["model"] == mid and r["units"] == "regions"
                     and abs(r["alpha"] - alpha) < 1e-9), key=lambda r: r["tau_mv"])
        if not rs:
            continue
        role = _role(mid, main)
        x = [r["tau_mv"] for r in rs]
        y = [r["test_yield"] for r in rs]
        ax.fill_between(x, [r["yield_lo"] for r in rs], [r["yield_hi"] for r in rs], color=SLOT[role], alpha=0.15,
                        linewidth=0)
        ax.plot(x, y, color=SLOT[role], linewidth=2, marker=MARK[role], markersize=6,
                markeredgecolor="white", markeredgewidth=1.5, label=_name(mid, main))
    ax.set_xscale("log")
    taus = sorted({r["tau_mv"] for r in op_rows})
    ax.set_xticks(taus, [f"{t:g}" for t in taus])
    ax.minorticks_off()
    ax.set_xlim(min(taus) * 0.9, max(taus) * 1.1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Tolerance τ (mV)")
    ax.set_ylabel("Share of test regions accepted")
    ax.set_title(f"Fig. 1. Yield at a guaranteed false-accept rate (α = {alpha:.2f}, δ = 0.10), test split",
                 loc="left", fontsize=9, color=TEXT)
    ax.legend(loc="lower right", fontsize=8)
    ax.annotate("Bands: 90 % record bootstrap. Yield 0: no threshold passes (accept_none).", (0.0, -0.2),
                xycoords="axes fraction", fontsize=7, color=TEXT2)
    return _save(fig, path)


def fig2_far_calibration(op_rows: list[dict[str, Any]], main: str, path: Path) -> str:
    plt = _plt()
    mids = [m for m in (main, "baseline1", "baseline2") if any(r["model"] == m for r in op_rows)]
    fig, axes = plt.subplots(1, len(mids), figsize=(3.1 * len(mids), 3.3), sharey=True)
    axes = np.atleast_1d(axes)
    taus = sorted({r["tau_mv"] for r in op_rows})
    alphas = sorted({r["alpha"] for r in op_rows})
    top = max(alphas) * 1.25
    for ax, mid in zip(axes, mids, strict=True):
        ax.plot([0, top], [0, top], color=TEXT2, linewidth=1, linestyle="--")
        for k, t in enumerate(taus):
            rs = sorted((r for r in op_rows if r["model"] == mid and r["units"] == "regions" and r["tau_mv"] == t),
                        key=lambda r: r["alpha"])
            rs = [r for r in rs if not r["accept_none"]]
            if not rs:
                continue
            x = np.array([r["alpha"] for r in rs]) + (k - (len(taus) - 1) / 2) * 0.0045
            y = np.array([r["test_far"] for r in rs])
            err = np.array([[r["test_far"] - r["far_lo"] for r in rs], [r["far_hi"] - r["test_far"] for r in rs]])
            ax.errorbar(x, y, yerr=np.clip(err, 0, None), fmt="o", color=RAMP[k % len(RAMP)], markersize=4.5,
                        elinewidth=1, capsize=0, markeredgecolor="white", markeredgewidth=0.8,
                        label=f"τ = {t:g} mV")
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_xticks(alphas)
        ax.set_title(_name(mid, main), fontsize=8.5, color=TEXT, loc="left")
        ax.set_xlabel("Target false-accept rate α")
    axes[0].set_ylabel("Realised false-accept rate, test")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[-1].legend(handles, labels, loc="upper left", fontsize=7, bbox_to_anchor=(1.0, 1.0))
    fig.suptitle("Fig. 2. Realised against target false-accept rate (90 % record bootstrap; dashed: y = x)",
                 x=0.01, ha="left", fontsize=9, color=TEXT)
    fig.tight_layout()
    return _save(fig, path)


def fig3_breakdown(rows: list[dict[str, Any]], main: str, path: Path, alpha: float) -> str:
    plt = _plt()
    mids = [m for m in (main, "baseline1", "baseline2") if any(r["model"] == m for r in rows)]
    ref = [r for r in rows if r["model"] == main]
    acq = sorted((r for r in ref if r["group_kind"] == "acquisition"), key=lambda r: -r["n"])
    tags = sorted((r for r in ref if r["group_kind"] == "artifact_tag"), key=lambda r: -r["n"])
    groups = [(r["group_kind"], r["group"], r["n"]) for r in acq + tags]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.6, 0.32 * len(groups) * len(mids) / 2 + 1.6), sharey=True)
    h = 0.8 / len(mids)
    ypos = np.arange(len(groups))[::-1].astype(float)
    ypos[: len(acq)] += 0.6                                      # a gap between the two kinds of group
    for j, mid in enumerate(mids):
        by = {(r["group_kind"], r["group"]): r for r in rows if r["model"] == mid}
        role = _role(mid, main)
        yy = ypos + (len(mids) - 1) / 2 * h - j * h
        yv = [by[(k, g)]["yield"] for k, g, _ in groups]
        fv = [by[(k, g)]["far"] if by[(k, g)]["accepted"] else np.nan for k, g, _ in groups]
        none = all(by[(k, g)]["accepted"] == 0 for k, g, _ in groups)
        label = _name(mid, main) + (": accepts nothing here (accept_none)" if none else "")
        a1.barh(yy, yv, height=h * 0.9, color=SLOT[role], label=label)
        a2.barh(yy, fv, height=h * 0.9, color=SLOT[role])
    a2.axvline(alpha, color=TEXT, linewidth=1, linestyle="--")
    a2.annotate(f"α = {alpha:.2f}", (alpha, ypos.max() + 0.55), xytext=(3, 0), textcoords="offset points",
                fontsize=7.5, color=TEXT)
    a1.set_yticks(ypos, [f"{g} ({'acq.' if k == 'acquisition' else 'tag'}, n={n:,})" for k, g, n in groups])
    a1.set_xlim(0, 1)
    a1.set_xlabel("Yield (share accepted)")
    a2.set_xlabel("Realised false-accept rate among accepted")
    for a in (a1, a2):
        a.grid(axis="y", visible=False)
    a2.set_xlim(0, max(0.2, alpha * 2))
    fig.suptitle("Fig. 3. Headline point (τ = 0.1 mV, α = 0.10) per acquisition type and artifact tag, test split",
                 x=0.01, ha="left", fontsize=9, color=TEXT)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    h_, l_ = a1.get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=len(mids), fontsize=7.5)

    return _save(fig, path)


def fig4_overlays(pages: Any, op: Any, examples: dict[str, str], path: Path,
                  repairs: list[dict[str, Any]]) -> list[str]:
    from ecgqg.runtime.package import draw_overlay

    plt = _plt()
    import cv2

    files = []
    panels = []
    for key in ("accepted", "flagged", "repaired"):
        iid = examples.get(key)
        if not iid:
            continue
        result, dec = pages.decide(iid, op)
        p = path.parent / f"fig4_{key}.png"
        draw_overlay(result, dec, p)
        files.append(p.name)
        st = [ld for ld, d in dec.leads.items() if d.status != "accepted"]
        row = pages.rows[iid]
        title = {"accepted": "every lead accepted", "flagged": "flagged lead, suspect spans shaded",
                 "repaired": "a limb lead rebuilt from accepted ones"}[key]
        extra = ""
        if key == "repaired":
            r = min((r for r in repairs if r["image_id"] == iid and r["applied"]),
                    key=lambda r: r["rebuilt_error_mv"])
            extra = (f"\n{r['lead']} rebuilt from {r['sources'].replace('+', ', ')}: true error "
                     f"{r['digitizer_error_mv']:.3f} → {r['rebuilt_error_mv']:.3f} mV (bound {r['bound_mv']:.3f})")
        elif st:
            extra = "\nnot accepted: " + ", ".join(f"{ld} ({dec.leads[ld].status})" for ld in st)
        panels.append((cv2.imread(str(p))[..., ::-1], f"({'abc'[len(panels)]}) {title} — {row.record_id}, "
                                                      f"{row.acquisition}{extra}"))
    if not panels:
        return files
    fig, axes = plt.subplots(len(panels), 1, figsize=(7.5, 4.9 * len(panels)))
    for ax, (img, title) in zip(np.atleast_1d(axes), panels, strict=True):
        ax.imshow(img)
        ax.set_axis_off()
        ax.set_title(title, fontsize=8.5, loc="left", color=TEXT)
    fig.suptitle("Fig. 4. Example overlays (green accepted, blue repaired, red flagged; shading: suspect spans "
                 "from the error map), headline point", x=0.01, ha="left", fontsize=9, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    files.insert(0, _save(fig, path))
    return files


def fig5_ablations(rank_rows: list[dict[str, Any]], op_rows: list[dict[str, Any]], main: str, path: Path) -> str:
    plt = _plt()
    order = [main, f"{main}_m0", "abl_image_only", "abl_no_grid", "baseline1", "baseline2"]
    mids = [m for m in order if any(r["model"] == m for r in rank_rows)]
    mids += sorted({r["model"] for r in rank_rows} - set(mids))
    rho = {r["model"]: r["spearman"] for r in rank_rows if r["subset"] == "all"}
    rho_g = {r["model"]: r["spearman"] for r in rank_rows if r["subset"] == "gain_off_5pct"}
    yld = {r["model"]: r["test_yield"] for r in op_rows if r["units"] == "regions" and r["point"] == "headline"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.6, 0.42 * len(mids) + 1.2), sharey=True)
    y = np.arange(len(mids))[::-1]
    cols = [SLOT.get(_role(m, main), OTHER) for m in mids]
    h = 0.38
    a1.barh(y + h / 2, [rho[m] for m in mids], height=h * 0.92, color=cols, label="all test regions")
    a1.barh(y - h / 2, [rho_g.get(m, np.nan) for m in mids], height=h * 0.92, color=cols, alpha=0.45,
            label="regions with gain off by > 5 %")
    for yi, m in zip(y, mids, strict=True):
        a1.annotate(f"{rho[m]:.3f}", (max(rho[m], 0), yi + h / 2), xytext=(3, 0), textcoords="offset points",
                    va="center", fontsize=7, color=TEXT)
        if m in yld:
            a2.annotate(f"{yld[m]:.3f}", (yld[m], yi), xytext=(3, 0), textcoords="offset points", va="center",
                        fontsize=7, color=TEXT)
    a2.barh(y, [yld.get(m, np.nan) for m in mids], height=0.6, color=cols)
    a1.set_yticks(y, [_name(m, main) for m in mids])
    a1.set_xlabel("Spearman ρ, predicted vs true log-error")
    a1.set_xlim(min(0, min(v for v in rho_g.values() if math.isfinite(v)) - 0.05), 1.08)
    a1.axvline(0, color=TEXT2, linewidth=0.8)
    a2.set_xlabel("Yield at the headline point (τ = 0.1 mV, α = 0.10)")
    a2.set_xlim(0, 1.08)
    for a in (a1, a2):
        a.grid(axis="y", visible=False)
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=7)
    fig.suptitle("Fig. 5. Ablations and baselines on the test split (paler bars: the gain-off subset)",
                 x=0.01, ha="left", fontsize=9, color=TEXT)
    fig.tight_layout()
    return _save(fig, path)


def fig6_pred_vs_true(test: Any, s: Any, op: Any, path: Path, rho: float) -> str:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    hb = ax.hexbin(s.u, test.log_err, gridsize=70, bins="log", mincnt=1, cmap="Blues", linewidths=0)
    lo = min(s.u.min(), test.log_err.min()) - 0.1
    hi = max(s.u.max(), test.log_err.max()) + 0.1
    ax.plot([lo, hi], [lo, hi], color=TEXT2, linewidth=1, linestyle="--")
    cut = math.log(op.tau_mv + 0.01)
    ax.axhline(cut, color=SLOT["baseline1"], linewidth=1.2)
    ax.annotate(f"true error = τ ({op.tau_mv:g} mV)", (hi, cut), xytext=(-3, 3), textcoords="offset points",
                ha="right", fontsize=7.5, color=TEXT)
    if not op.accept_none:
        ax.axvline(op.threshold_u, color=TEXT, linewidth=1.2)
        ax.annotate(f"threshold u = {op.threshold_u:.3f}\n(accept to the left)", (op.threshold_u, lo),
                    xytext=(3, 6), textcoords="offset points", fontsize=7.5, color=TEXT)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Predicted log-error u (ensemble mean)")
    ax.set_ylabel("True log-error log(e + 0.01)")
    ax.grid(False)
    cb = fig.colorbar(hb, ax=ax, shrink=0.8)
    cb.set_label("regions per cell (log scale)", color=TEXT2)
    ax.set_title(f"Fig. 6. Predicted against true log-error, {len(s.u):,} test regions (Spearman ρ {rho:.3f})",
                 loc="left", fontsize=9, color=TEXT)
    return _save(fig, path)


def make_all(out: Path, tables: dict[str, list[dict[str, Any]]], test: Any, main: Any, scorers: dict[str, Any],
             head: Any, pages: Any, examples: dict[str, str]) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    m = main.model_id
    op = tables["operating_points"]
    rho = next(r["spearman"] for r in tables["ranking"] if r["model"] == m and r["subset"] == "all")
    figs: dict[str, Any] = {
        "fig1": fig1_yield_vs_tau(op, m, out / "fig1_yield_vs_tau.png", head.alpha),
        "fig2": fig2_far_calibration(op, m, out / "fig2_far_realised_vs_target.png"),
        "fig3": fig3_breakdown(tables["breakdown"], m, out / "fig3_breakdown.png", head.alpha),
        "fig5": fig5_ablations(tables["ranking"], op, m, out / "fig5_ablations.png"),
        "fig6": fig6_pred_vs_true(test, main, head, out / "fig6_pred_vs_true.png", rho),
    }
    if pages is not None:
        figs["fig4"] = fig4_overlays(pages, head, examples, out / "fig4_overlays.png", tables.get("repair", []))
        figs["fig4_examples"] = examples
    else:
        figs["fig4"] = None
    return figs
