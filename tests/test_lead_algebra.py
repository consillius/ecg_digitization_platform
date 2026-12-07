"""A4 Lead algebra: layout table and exact limb-lead relations, tested on true PTB-XL signals."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import ptbxl_records

from ecgqg.contracts.versions import N_SAMPLES, RHYTHM_KEY, STANDARD_REGION_IDS
from ecgqg.core.lead_algebra import LIMB_COEFFS, limb_from_basis, repair, window

RECORDS = ptbxl_records()
needs_ptbxl = pytest.mark.skipif(not RECORDS, reason="PTB-XL records not in data/ptbxl")


def _truth(path) -> dict[str, np.ndarray]:
    from synth_pages import read_ptbxl

    return read_ptbxl(path)


def _signals(truth: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Digitizer-shaped signals: each lead only inside its standard window, plus the rhythm strip."""
    out = {}
    for rid in STANDARD_REGION_IDS:
        if rid.startswith(RHYTHM_KEY):
            continue
        s = np.full(N_SAMPLES, np.nan)
        t0, t1 = window(rid)
        s[int(t0 * 500):int(t1 * 500)] = truth[rid][int(t0 * 500):int(t1 * 500)]
        out[rid] = s
    out[RHYTHM_KEY] = truth["II"].copy()
    return out


def test_window_table():
    expect = {"I": 0, "II": 0, "III": 0, "aVR": 1, "aVL": 1, "aVF": 1, "V1": 2, "V2": 2, "V3": 2,
              "V4": 3, "V5": 3, "V6": 3}
    for lead, c in expect.items():
        assert window(lead) == (2.5 * c, 2.5 * (c + 1))
    for k in range(4):
        assert window(f"II-rhythm#{k}") == (2.5 * k, 2.5 * (k + 1))


def test_window_non_standard_uses_digitizer_report(fixture_result):
    res, _ = fixture_result
    other = res.model_copy(update={"layout_id": "other"})
    r = other.region("V2")
    assert window("V2", other) == (r.t0, r.t1)


@needs_ptbxl
@pytest.mark.parametrize("rec", RECORDS, ids=lambda p: p.name)
def test_relations_hold_on_ptbxl(rec):
    truth = _truth(rec)
    derived = limb_from_basis(truth["I"], truth["II"])
    for lead in LIMB_COEFFS:
        assert np.max(np.abs(derived[lead] - truth[lead])) <= 0.01, lead


@needs_ptbxl
@pytest.mark.parametrize("rec", RECORDS[:5], ids=lambda p: p.name)
def test_repair_is_exact_from_any_two_independent_leads(rec):
    truth = _truth(rec)
    sig = _signals(truth)
    # window 0: from II and III rebuild I; window 1: from aVR and aVL rebuild aVF
    rep = repair(sig, accepted={"II", "III", "aVR", "aVL"})
    assert set(rep) == {"I", "aVF"}
    for lead in ("I", "aVF"):
        t0, t1 = window(lead)
        sl = slice(int(t0 * 500), int(t1 * 500))
        assert np.max(np.abs(rep[lead].signal[sl] - truth[lead][sl])) <= 0.01
        assert np.isnan(np.delete(rep[lead].signal, np.arange(sl.start, sl.stop))).all()
    assert rep["I"].sources == ["II", "III"]


@needs_ptbxl
def test_rhythm_tile_counts_as_lead_ii():
    truth = _truth(RECORDS[0])
    sig = _signals(truth)
    rep = repair(sig, accepted={"III", "II-rhythm#0"})
    assert set(rep) == {"I", "II"}
    sl = slice(0, 1250)
    assert np.max(np.abs(rep["I"].signal[sl] - truth["I"][sl])) <= 0.01
    assert set(rep["I"].sources) == {"III", "II-rhythm#0"}


@needs_ptbxl
def test_no_repair_without_two_independent_directions():
    truth = _truth(RECORDS[0])
    sig = _signals(truth)
    assert repair(sig, accepted={"II", "II-rhythm#0"}) == {}           # both measure II
    assert repair(sig, accepted={"I"}) == {}                             # one measurement
    assert repair(sig, accepted={"I", "aVL"}) == {}                      # different windows
    assert repair(sig, accepted=set(), layout_id="other") == {}


@needs_ptbxl
def test_chest_leads_are_never_repaired():
    sig = _signals(_truth(RECORDS[0]))
    rep = repair(sig, accepted={"I", "II", "aVR", "aVL"})
    assert not set(rep) & {"V1", "V2", "V3", "V4", "V5", "V6"}
    assert set(rep) == {"III", "aVF"}


@needs_ptbxl
def test_propagated_bound_covers_true_error():
    rng = np.random.default_rng(3)
    truth = _truth(RECORDS[1])
    noisy = {k: v + rng.normal(0, s, v.shape) for (k, v), s in
             zip(truth.items(), [0.02, 0.05, 0.03, 0.04, 0.02, 0.06, 0, 0, 0, 0, 0, 0], strict=True)}
    sig = _signals(noisy)
    sl = slice(0, 1250)
    bounds = {rid: float(np.sqrt(np.mean((sig[rid][sl] - truth[rid][sl]) ** 2))) for rid in ("I", "II")}
    rep = repair(sig, accepted={"I", "II"}, bounds=bounds)
    r = rep["III"]
    true_err = float(np.sqrt(np.mean((r.signal[sl] - truth["III"][sl]) ** 2)))
    expected_bound = sum(abs(r.weights[s]) * bounds[s] for s in r.sources)
    assert r.bound_mv == pytest.approx(expected_bound)
    assert true_err <= r.bound_mv


@needs_ptbxl
def test_inverse_square_weighting_helps_when_one_source_is_noisy():
    rng = np.random.default_rng(5)
    truth = _truth(RECORDS[2])
    sig = _signals(truth)
    sl = slice(0, 1250)
    sig["II"][sl] += rng.normal(0, 0.2, 1250)           # bad II, good III and rhythm tile
    sig[RHYTHM_KEY][sl] += rng.normal(0, 0.01, 1250)
    sig["III"][sl] += rng.normal(0, 0.01, 1250)
    acc = {"II", "III", "II-rhythm#0"}
    equal = repair(sig, acc)["I"].signal[sl]
    weighted = repair(sig, acc, bounds={"II": 0.2, "III": 0.01, "II-rhythm#0": 0.01})["I"].signal[sl]
    rms = lambda x: float(np.sqrt(np.mean((x - truth["I"][sl]) ** 2)))  # noqa: E731
    assert rms(weighted) < rms(equal) / 2
