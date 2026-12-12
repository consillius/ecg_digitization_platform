"""E2: results/report.md, the evaluator's numbers in readable form (every value is also in
metrics.json and tables/*.csv)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any


def _f(v: Any, nd: int = 3) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    if isinstance(v, bool):
        return "yes" if v else "**no**"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    if isinstance(v, int):
        return f"{v:,}"
    return str(v)


def _table(rows: list[dict[str, Any]], cols: list[tuple[str, str]], nd: int = 3) -> str:
    head = "| " + " | ".join(h for _, h in cols) + " |\n|" + "---|" * len(cols) + "\n"
    return head + "".join("| " + " | ".join(_f(r.get(k), nd) for k, _ in cols) + " |\n" for r in rows)


def write_report(path: Path, m: dict[str, Any], t: dict[str, list[dict[str, Any]]]) -> None:
    model = m["model"]
    te = m["test"]
    L: list[str] = [f"# Evaluation of {model} on the test split\n",
                    f"{te['regions']:,} labelled regions from {te['pages']:,} pages of {te['records']} held-out "
                    f"records "
                    f"({te['unlabelable_regions']:,} regions unlabelable: {te['unlabelable_reasons']}). "
                    f"Median true error {te['error_median_mv']:.3f} mV; {te['bad_share@0.1']:.1%} above 0.1 mV. "
                    f"Intervals: 90 % record-level bootstrap. Generated {m['created_at']} at commit "
                    f"{m['code_commit'][:12]}.\n",
                    "## Success criteria (section 1)\n"]
    for k, c in m["success_criteria"].items():
        st = "met" if c["met"] else ("**not met**" if c["met"] is False else "checked outside the evaluator")
        L.append(f"- **{k}**: {st}. {c['measured']}")
    L.append("\n## Guarantee and yield at every operating point\n")
    rows = [r for r in t["operating_points"]]
    L.append(_table(rows, [("model", "Scorer"), ("units", "Units"), ("tau_mv", "τ"), ("alpha", "α"),
                           ("threshold_u", "u ≤"), ("calib_yield", "Calib yield"), ("test_yield", "Test yield"),
                           ("test_far", "Test FAR"), ("far_lo", "FAR lo"), ("far_hi", "FAR hi"),
                           ("far_le_alpha", "FAR ≤ α")]))
    L.append("\n## Breakdown at the headline point\n")
    L.append(_table([r for r in t["breakdown"] if r["model"] == model],
                    [("group_kind", "Kind"), ("group", "Group"), ("n", "Regions"), ("bad_share", "Bad share"),
                     ("yield", "Yield"), ("far", "FAR"), ("far_lo", "FAR lo"), ("far_hi", "FAR hi"),
                     ("far_le_alpha", "FAR ≤ α")]))
    w = m["headline"].get("worst_group", {})
    if w:
        L.append("\nWorst groups by realised FAR: " + "; ".join(
            f"{k} **{v['group']}** FAR {v['far']:.3f} ({v['far_lo']:.3f}–{v['far_hi']:.3f}), yield {v['yield']:.3f}"
            for k, v in w.items()) + ". The guarantee is marginal over the test population, not per group.\n")
    L.append("\n## Ranking and detection\n")
    L.append(_table(t["ranking"], [("model", "Scorer"), ("subset", "Subset"), ("n", "Regions"),
                                   ("spearman", "Spearman ρ"), ("auroc@0.05", "AUROC 0.05"),
                                   ("auroc@0.1", "AUROC 0.1"), ("auroc@0.2", "AUROC 0.2")]))
    L.append("\n## Localisation (map head)\n")
    L.append(_table(t["localisation"], [("model", "Scorer"), ("tau_mv", "τ"), ("bad_regions", "Bad regions"),
                                        ("hit_rate", "Hit rate"), ("random_slice_hit_rate", "Random slice")]))
    L.append("\n## Error bound coverage (target 0.90)\n")
    L.append(_table(t["bound_coverage"], [("model", "Scorer"), ("subset", "Subset"), ("n", "Regions"),
                                          ("coverage", "Coverage"), ("median_bound_mv", "Median bound"),
                                          ("median_error_mv", "Median error")]))
    L.append("\n## Error anatomy (bad regions at τ = 0.1 mV)\n")
    L.append(_table(t["error_anatomy"], [("model", "Scorer"), ("grouping", "Grouping"), ("kind", "Kind"),
                                         ("bad_regions", "Bad regions"), ("share_of_bad", "Share"),
                                         ("caught_share", "Flagged share"), ("median_error_mv", "Median error"),
                                         ("missed_median_error_mv", "Median error, missed")]))
    if t.get("quality"):
        L.append("\n## Digitizer quality before and after gating\n")
        L.append(_table(t["quality"], [("model", "Gate"), ("subset", "Regions"), ("n", "n"),
                                       ("snr_db_median", "SNR median dB"), ("snr_db_p10", "SNR p10 dB"),
                                       ("pearson_median", "r median"), ("pearson_p10", "r p10"),
                                       ("share_r_below_0.9", "Share r < 0.9")]))
    if m.get("repair"):
        rp = m["repair"]
        L.append(f"\n## Limb-lead repair (headline point)\n\n{rp['flagged_limb_regions']:,} flagged limb-lead "
                 f"regions on the test pages.\n")
        rr = [{"set": k, **rp[k]} for k in ("rebuildable", "applied", "not_applied")]
        L.append(_table(rr, [("set", "Rebuilds"), ("n", "Leads"), ("error_median_mv", "Median true error"),
                             ("share_le_tau", "Share ≤ τ"), ("bound_holds", "Bound holds"),
                             ("digitizer_error_median_mv", "Digitizer's error"), ("improved_share", "Improved")]))
    if m.get("consistency"):
        L.append("\n## Runtime against evaluator (Stage 4 consistency)\n")
        L.append(_table(m["consistency"]["runs"], [("run", "Run"), ("bundle", "Bundle"), ("calibrated", "Calibrated"),
                                                   ("pages", "Pages"), ("leads", "Leads"), ("match", "Match"),
                                                   ("match_share", "Share")]))
    if t.get("runtime"):
        L.append("\n## Runtime\n")
        L.append(_table(t["runtime"], [("stage", "Stage"), ("machine", "Machine"), ("placement", "Placement"),
                                       ("workers", "Workers"), ("images", "Pages"), ("median_s", "Median s/page"),
                                       ("p90_s", "p90 s/page")]))
    f = m.get("figures", {})
    L.append("\n## Figures\n")
    for k in ("fig1", "fig2", "fig3", "fig4", "fig5", "fig6"):
        v = f.get(k)
        name = v[0] if isinstance(v, list) and v else v
        if name:
            L.append(f"![{k}](figures/{name})\n")
    if m.get("missing"):
        L.append(f"\nNot computed: {', '.join(m['missing'])}.\n")
    path.write_text("\n".join(L) + "\n")
