"""C3 calibrator: the statistics of section 7 against their definitions, the guarantee in
simulation, and the refusals of section 3 C3."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from ecgqg.contracts import (
    LabelRow,
    PredictionRow,
    Provenance,
    SplitFile,
    load_calibration,
    save_labels,
    save_predictions,
    save_splits,
)
from ecgqg.contracts.versions import STANDARD_REGION_IDS, region_lead
from ecgqg.learn import calibrate as C3

GRID = C3.load_grid(C3.default_grid_file())


# ------------------------------------------------------------------ statistics
def test_shipped_grid_is_the_design_grid() -> None:
    assert GRID.delta == 0.10 and GRID.alpha_bound == 0.10 and GRID.min_accept == 50
    assert GRID.taus_mv == [0.05, 0.10, 0.20] and GRID.alphas == [0.05, 0.10, 0.20]
    names = [GRID.name(t, a) for t, a in GRID.points()]
    assert len(names) == 9 and len(set(names)) == 9 and GRID.name(0.10, 0.10) == "headline"


def test_grid_config_refuses_a_headline_off_the_grid() -> None:
    raw = GRID.model_dump() | {"headline": {"tau_mv": 0.3, "alpha": 0.1}}
    with pytest.raises(ValueError, match="headline"):
        C3.GridConfig.model_validate(raw)
    with pytest.raises(ValueError):
        C3.GridConfig.model_validate(GRID.model_dump() | {"gamma": 1})


def test_candidates_are_observed_percentiles_from_the_first_that_accepts_enough() -> None:
    u = np.arange(1000, dtype=float)
    lam = C3.candidates(u, 50)
    assert lam[0] == 49 and lam[-1] == 999 and len(lam) == 96     # percentiles 5..100
    assert set(lam) <= set(u)
    tied = np.repeat([0.0, 1.0, 2.0], [600, 300, 100])            # ties merge into one candidate each
    assert list(C3.candidates(tied, 50)) == [0.0, 1.0, 2.0]
    assert len(C3.candidates(np.arange(30.0), 50)) == 0


def _brute_force(u, err, tau, alpha, delta, min_accept):
    """Section 7.2 written out literally: the binomial sum and the walk."""
    lam = C3.candidates(u, min_accept)
    passed = None
    for x in lam:
        a = int((u <= x).sum())
        b = int(((u <= x) & (err > tau)).sum())
        p = sum(math.comb(a, k) * alpha ** k * (1 - alpha) ** (a - k) for k in range(b + 1))
        if p > delta:
            break
        passed = (x, a, b)
    return passed


@pytest.mark.parametrize("seed", range(5))
def test_learn_then_test_matches_the_definition(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = 400
    u = np.round(rng.normal(size=n), 1)                          # rounding makes ties
    err = np.exp(u + rng.normal(scale=0.7, size=n)) * 0.05
    for tau, alpha in GRID.points():
        got = C3.learn_then_test(u, err, tau, alpha, 0.1, 50)
        want = _brute_force(u, err, tau, alpha, 0.1, 50)
        if want is None:
            assert got["accept_none"] and got["threshold_u"] == -math.inf and got["calib_yield"] == 0
        else:
            assert not got["accept_none"]
            assert (got["threshold_u"], got["accepted"], got["bad"]) == want
            assert got["calib_yield"] == want[1] / n and got["calib_far"] == want[2] / want[1]


def test_the_guarantee_holds_in_simulation() -> None:
    """u ~ U(0, 1) and a region is bad with probability u, so the true false-accept rate of
    threshold λ is λ / 2. Over many calibration sets, the chosen λ̂ may have a true rate above α
    in at most a share δ of them."""
    rng = np.random.default_rng(0)
    alpha, delta, n, trials = 0.10, 0.10, 2000, 400
    over, lams = 0, []
    for _ in range(trials):
        u = rng.uniform(size=n)
        err = np.where(rng.uniform(size=n) < u, 1.0, 0.0)
        r = C3.learn_then_test(u, err, 0.5, alpha, delta, 50)
        over += (not r["accept_none"]) and r["threshold_u"] / 2 > alpha
        lams.append(r["threshold_u"])
    assert over / trials <= delta
    # and it is not vacuous: the median threshold is close to the true limit λ = 0.2. Some sets end
    # accept_none, because the strictest candidate accepts only ~50 units and the walk stops at its
    # first failure (ADR-041); they stay a minority.
    assert 0.12 < np.median(lams) <= 0.2
    assert np.mean(np.isinf(lams)) < 0.2


def test_accept_none_when_even_the_strictest_candidate_fails() -> None:
    u = np.linspace(0, 1, 500)
    r = C3.learn_then_test(u, np.ones(500), 0.1, 0.1, 0.1, 50)
    assert r["accept_none"] and r["threshold_u"] == -math.inf and r["accepted"] == 0
    r = C3.learn_then_test(u[:20], np.zeros(20), 0.1, 0.1, 0.1, 50)   # too few units to test anything
    assert r["accept_none"] and r["n_candidates"] == 0


def test_conformal_factor_is_the_rank_of_the_definition_and_covers() -> None:
    rng = np.random.default_rng(1)
    u = rng.normal(-2, 1, size=999)
    err = np.exp(u + rng.normal(scale=0.5, size=999))
    s = np.sort((err + 0.01) / np.exp(u))
    assert C3.conformal_factor(u, err, 0.10) == s[math.ceil(1000 * 0.9) - 1]
    q = C3.conformal_factor(u, err, 0.10)
    u2 = rng.normal(-2, 1, size=20000)                            # fresh exchangeable regions
    err2 = np.exp(u2 + rng.normal(scale=0.5, size=20000))
    assert 0.89 <= float((err2 <= q * np.exp(u2) - 0.01).mean()) <= 0.92
    with pytest.raises(C3.CalibrateError):
        C3.conformal_factor(u[:5], err[:5], 0.10)


def test_strict_units_take_one_region_per_record_reproducibly() -> None:
    recs = [f"r{i // 16}" for i in range(16 * 30)]
    a, b = C3.strict_units(recs, 0), C3.strict_units(recs, 0)
    assert np.array_equal(a, b) and len(a) == 30
    assert sorted(recs[i] for i in a) == sorted(set(recs))
    assert not np.array_equal(a, C3.strict_units(recs, 1))


# ------------------------------------------------------------------ the service
DIG = "d" * 40


def _tables(tmp: Path, n_records: int = 40, seed: int = 0, split_of=lambda r: "calib") -> dict[str, Path]:
    """A split file, a label table and a prediction table: n_records records x 2 images x 16
    regions, with errors that grow with the score."""
    rng = np.random.default_rng(seed)
    recs = {f"D0_{i:06d}": split_of(i) for i in range(n_records)}
    split = SplitFile.build(recs | {"D0_999999": "test"}, 17)
    save_splits(split, tmp / "splits.json")
    labels, preds = [], []
    for k, rid in enumerate(recs):
        for img in range(2):
            iid = f"{k:08x}{img:08x}"
            for reg in STANDARD_REGION_IDS:
                u = float(rng.normal(-2.5, 0.8))
                e = float(np.exp(u + rng.normal(scale=0.4)))
                labels.append(LabelRow(image_id=iid, record_id=rid, split=recs[rid], region_id=reg,
                                       lead=region_lead(reg), source="ptbxl", acquisition="scan", artifact_tags=[],
                                       error_mv=e, log_error=math.log(e + 0.01), error_map=[0.0] * 24,
                                       best_shift_ms=0.0, gain=1.0, offset_mv=0.0, label_status="ok", reason=None))
                preds.append(PredictionRow(image_id=iid, region_id=reg, split=recs[rid], model_id="ens_t", u=u,
                                           sigma=0.0, error_map_pred=[], members=[u]))
    # one unlabelable region in the split: it must not need a score
    labels.append(labels[0].model_copy(update={"image_id": "f" * 16, "label_status": "unlabelable",
                                               "reason": "image_failed:NO_GRID", "error_mv": float("nan")}))
    save_labels(labels, tmp / "labels.parquet", Provenance(digitizer_commit=DIG, split_hash=split.hash))
    save_predictions(preds, tmp / "pred.parquet",
                     Provenance(digitizer_commit=DIG, renderer_version="1.1", split_hash=split.hash))
    return {"splits": tmp / "splits.json", "labels": tmp / "labels.parquet", "pred": tmp / "pred.parquet"}


def test_cli_calibrate_writes_every_point_and_its_report(tmp_path: Path) -> None:
    from ecgqg.cli import main

    t = _tables(tmp_path)
    out = tmp_path / "cal" / "calibration.json"
    assert main(["calibrate", "--pred", str(t["pred"]), "--labels", str(t["labels"]), "--splits",
                 str(t["splits"]), "--out", str(out)]) == 0
    cal = load_calibration(out)
    assert cal.model_id == "ens_t" and cal.digitizer_commit == DIG and cal.renderer_version == "1.1"
    assert cal.n_calib_regions == 40 * 2 * 16
    assert len(cal.operating_points) == 9 and {op.delta for op in cal.operating_points} == {0.10}
    rep = json.loads((out.parent / "calibration.json.report.json").read_text())
    assert rep["units"] == "regions" and rep["n_records"] == 40 and rep["scorer"] is None
    for op in cal.operating_points:
        r = rep["regions"]["points"][op.name]
        assert op.threshold_u == r["threshold_u"] and op.q_hat == rep["regions"]["q_hat"]
        assert op.accept_none or op.calib_far <= op.alpha + 0.05   # the observed rate sits near or below α
        assert rep["strict"]["points"][op.name]["much_tighter"] in (True, False)
    # looser α accepts at least as much
    yields = [cal.point(GRID.name(0.1, a)).calib_yield for a in GRID.alphas]
    assert yields == sorted(yields)


def test_strict_units_go_into_the_file_when_asked(tmp_path: Path) -> None:
    t = _tables(tmp_path, n_records=120)
    out = tmp_path / "strict.json"
    assert C3.run(str(t["pred"]), str(t["labels"]), str(t["splits"]), str(out), units="strict") == 0
    cal = load_calibration(out)
    rep = json.loads((tmp_path / "strict.json.report.json").read_text())
    assert cal.n_calib_regions == 120 and rep["units"] == "strict"
    assert cal.point("headline").q_hat == rep["strict"]["q_hat"]


def test_accept_none_round_trips_through_the_file(tmp_path: Path) -> None:
    t = _tables(tmp_path, n_records=2)                # 64 regions: τ 0.05 at α 0.05 cannot pass
    out = tmp_path / "c.json"
    assert C3.run(str(t["pred"]), str(t["labels"]), str(t["splits"]), str(out)) == 0
    op = load_calibration(out).point("tau0.05_alpha0.05")
    assert op.accept_none and op.threshold_u == -math.inf and op.calib_yield == 0
    assert json.loads((tmp_path / "c.json.report.json").read_text())["strict"]["q_hat"] is None
    # two records are too few for a strict error bound: asking for the strict file is refused
    assert C3.run(str(t["pred"]), str(t["labels"]), str(t["splits"]), str(tmp_path / "s.json"), units="strict") == 2


def _rewrite(path: Path, kind: str, rows: list, prov: Provenance) -> None:
    (save_predictions if kind == "pred" else save_labels)(rows, path, prov)


@pytest.mark.parametrize("fault", ["other_split_file", "digitizer", "unscored", "unlabelled", "test_row",
                                   "two_models", "grid"])
def test_inconsistent_inputs_are_refused(tmp_path: Path, fault: str) -> None:
    from ecgqg.contracts import load_labels, load_predictions, read_provenance

    t = _tables(tmp_path)
    preds, pprov = load_predictions(t["pred"]), read_provenance(t["pred"])
    grid = None
    if fault == "other_split_file":
        save_splits(SplitFile.build({"D0_000000": "calib", "D0_000001": "test"}, 17), t["splits"])
    elif fault == "digitizer":
        _rewrite(t["pred"], "pred", preds, pprov.model_copy(update={"digitizer_commit": "e" * 40}))
    elif fault == "unscored":
        _rewrite(t["pred"], "pred", preds[1:], pprov)
    elif fault == "unlabelled":
        _rewrite(t["pred"], "pred", preds + [preds[0].model_copy(update={"image_id": "f" * 16})], pprov)
    elif fault == "test_row":
        _rewrite(t["pred"], "pred", [preds[0].model_copy(update={"split": "test"})] + preds[1:], pprov)
    elif fault == "two_models":
        _rewrite(t["pred"], "pred", [preds[0].model_copy(update={"model_id": "x"})] + preds[1:], pprov)
    elif fault == "grid":
        grid = tmp_path / "grid.yaml"
        grid.write_text(yaml.safe_dump(GRID.model_dump() | {"delta": 1.5}))
    assert load_labels(t["labels"])                    # the label table itself is fine
    out = tmp_path / "calibration.json"
    assert C3.run(str(t["pred"]), str(t["labels"]), str(t["splits"]), str(out),
                  grid=str(grid) if grid else None) == 2
    assert not out.exists()


def test_a_label_whose_record_is_not_calib_in_the_split_file_is_refused(tmp_path: Path) -> None:
    t = _tables(tmp_path)
    from ecgqg.contracts import load_splits

    split = load_splits(t["splits"])
    recs = dict(split.records)
    recs["D0_000003"] = "test"                         # same hash would be impossible: rebuild everything
    new = SplitFile.build(recs, 17)
    save_splits(new, t["splits"])
    from ecgqg.contracts import load_labels, load_predictions, read_provenance

    for key, loader, kind in (("labels", load_labels, "labels"), ("pred", load_predictions, "pred")):
        prov = read_provenance(t[key]).model_copy(update={"split_hash": new.hash})
        _rewrite(t[key], kind, loader(t[key]), prov)
    assert C3.run(str(t["pred"]), str(t["labels"]), str(t["splits"]), str(tmp_path / "c.json")) == 2
