"""D5 Gate and repairer: turn region scores into lead statuses (design contract, sections 3 D5,
5.3 and 7.4–7.5).

    decide(scores, result, point) -> LeadDecisions

Gate (7.4). A region is accepted when u <= the operating point's threshold, never at an
`accept_none` point. Its error bound is q̂ × exp(u) − 0.01 mV, floored at 0 (the label floor).
The II-rhythm lead takes the largest of its four tile scores. A non-standard layout was never
calibrated (its regions are unlabelled, ADR-032), so all its leads are flagged.

Suspect spans (5.3). Error-map position k of a region covers [t0 + kΔ, t0 + (k + 1)Δ),
Δ = (t1 − t0) / 24. Positions whose predicted log-error exceeds log(τ + 0.01) are marked and
adjacent ones merged. For II-rhythm, the spans of its four tiles are joined.

Repair (7.5). A4's `repair()` rebuilds each flagged limb lead from the accepted limb leads and
rhythm tiles of its time window, weighted by 1/bound². A rebuild is applied only when its
propagated bound is at most τ; the lead is then `repaired`, its signal replaced in its window,
its bound the propagated one, its suspect spans cleared. Otherwise it stays flagged.

No decision uses anything but the scores, the digitizer result and the bundle's calibration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ecgqg.contracts.versions import ERROR_MAP_LEN, SIGNAL_KEYS, STANDARD_LAYOUT_ID, region_signal_key
from ecgqg.core.lead_algebra import repair

LABEL_FLOOR_MV = 0.01


@dataclass
class LeadDecision:
    status: str                       # accepted | repaired | flagged
    u: float | None
    error_bound_mv: float | None
    suspect_spans_s: list[tuple[float, float]]
    repaired_from: list[str] | None = None
    note: str | None = None           # why a lead was flagged other than by its score


@dataclass
class LeadDecisions:
    leads: dict[str, LeadDecision]
    signals: dict[str, np.ndarray]    # final signals: repaired leads rebuilt, all others the digitizer's
    regions: dict[str, dict[str, Any]] = field(default_factory=dict)   # per region: u, accepted, bound


def error_bound(u: float, q_hat: float) -> float:
    if not math.isfinite(u):
        return math.inf
    return max(q_hat * math.exp(u) - LABEL_FLOOR_MV, 0.0)


def suspect_spans(error_map: list[float], t0: float, t1: float, tau_mv: float) -> list[tuple[float, float]]:
    if len(error_map) != ERROR_MAP_LEN:
        return []
    cut = math.log(tau_mv + LABEL_FLOOR_MV)
    dt = (t1 - t0) / ERROR_MAP_LEN
    spans: list[tuple[float, float]] = []
    for k, v in enumerate(error_map):
        if v > cut:
            a, b = t0 + k * dt, t0 + (k + 1) * dt
            if spans and abs(spans[-1][1] - a) < 1e-9:
                spans[-1] = (spans[-1][0], b)
            else:
                spans.append((a, b))
    return [(round(a, 4), round(min(b, 10.0), 4)) for a, b in spans]


def decide(scores: Any, result: Any, point: Any) -> LeadDecisions:
    """scores: inspector.RegionScores; result: DigitizerResult; point: contracts.OperatingPoint."""
    standard = result.layout_id == STANDARD_LAYOUT_ID
    regions: dict[str, dict[str, Any]] = {}
    for r in result.regions:
        s = scores.regions.get(r.region_id)
        u = s.u if s is not None else math.inf
        ok = standard and not point.accept_none and u <= point.threshold_u
        regions[r.region_id] = {"u": u, "accepted": bool(ok), "bound": error_bound(u, point.q_hat),
                                "spans": suspect_spans(s.error_map, r.t0, r.t1, point.tau_mv) if s else [],
                                "render_error": s.render_error if s else "not scored"}

    leads: dict[str, LeadDecision] = {}
    for key in SIGNAL_KEYS:
        ids = [rid for rid in regions if region_signal_key(rid) == key]
        if not ids:
            leads[key] = LeadDecision("flagged", None, None, [], note="no region for this lead on the page")
            continue
        u = max(regions[rid]["u"] for rid in ids)
        spans = sorted(sp for rid in ids for sp in regions[rid]["spans"])
        note = None
        if not standard:
            note = f"layout '{result.layout_id}' is not calibrated"
        elif point.accept_none:
            note = f"operating point '{point.name}' accepts nothing"
        elif any(regions[rid]["render_error"] for rid in ids):
            note = "; ".join(f"{rid}: {regions[rid]['render_error']}" for rid in ids if regions[rid]["render_error"])
        status = "accepted" if all(regions[rid]["accepted"] for rid in ids) else "flagged"
        leads[key] = LeadDecision(status, None if math.isinf(u) else u, _finite(error_bound(u, point.q_hat)),
                                  spans, note=note)

    signals = {k: np.asarray(v, dtype=np.float64).copy() for k, v in result.signals.items()}
    if standard and not point.accept_none:
        accepted = {rid for rid, r in regions.items() if r["accepted"]}
        bounds = {rid: regions[rid]["bound"] for rid in accepted}
        for lead, rep in repair(result.signals, accepted, bounds, result.layout_id, result.fs).items():
            if rep.bound_mv is None or rep.bound_mv > point.tau_mv or leads[lead].status != "flagged":
                continue
            sl = ~np.isnan(rep.signal)
            signals[lead][sl] = rep.signal[sl]
            d = leads[lead]
            leads[lead] = LeadDecision("repaired", d.u, rep.bound_mv, [], sorted(rep.sources), note=d.note)
    return LeadDecisions(leads, signals, regions)


def _finite(v: float) -> float | None:
    return v if math.isfinite(v) else None
