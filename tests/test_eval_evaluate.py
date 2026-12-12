"""E2 evaluator: the results against hand computation on synthetic tables, determinism, and the
refusals of section 3 E2 (reads only the test split)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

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
from ecgqg.eval import evaluate as E2
from ecgqg.learn import calibrate as C3

DIG = "d" * 40
TAGS = [[], ["wrinkle"], ["stain", "mould"]]


def _world(tmp: Path, n_records: int = 60, seed: int = 0) -> dict[str, Path]:
    """Calibration and test records, 2 pages x 16 regions each, a good scorer and a noisy one,
    both calibrated with C3."""
    rng = np.random.default_rng(seed)
    recs = {f"D0_{i:06d}": ("calib" if i % 2 == 0 else "test") for i in range(n_records)}
    recs["D0_999999"] = "train"
    split = SplitFile.build(recs, 17)
    save_splits(split, tmp / "splits.json")
    labels, preds = [], {"ens_t": [], "baseline1": []}
    for k, rid in enumerate(recs):
        for img in range(2):
            iid = f"{k:08x}{img:08x}"
            acq = "scan" if img == 0 else "photo"
            for reg in STANDARD_REGION_IDS:
                y = float(rng.normal(-2.6, 0.7))
                e = max(math.exp(y) - 0.01, 0.0)
                gain = float(1 + rng.normal(scale=0.06))
                labels.append(LabelRow(image_id=iid, record_id=rid, split=recs[rid], region_id=reg,
                                       lead=region_lead(reg), source="ptbxl", acquisition=acq,
                                       artifact_tags=TAGS[k % 3], error_mv=e, log_error=math.log(e + 0.01),
                                       error_map=list(rng.normal(y, 0.3, 24)), best_shift_ms=float(rng.choice([0, 40])),
                                       gain=gain, offset_mv=0.0, label_status="ok", reason=None))
                for mid, noise in (("ens_t", 0.15), ("baseline1", 0.8)):
                    u = y + float(rng.normal(scale=noise))
                    preds[mid].append(PredictionRow(
                        image_id=iid, region_id=reg, split=recs[rid], model_id=mid, u=u, sigma=0.0,
                        error_map_pred=list(rng.normal(y, 0.3, 24)) if mid == "ens_t" else [], members=[u]))
    labels.append(labels[-1].model_copy(update={"image_id": "f" * 16, "label_status": "unlabelable",
                                                "reason": "image_failed:NO_GRID", "error_mv": float("nan")}))
    prov = Provenance(digitizer_commit=DIG, split_hash=split.hash)
    save_labels(labels, tmp / "labels.parquet", prov)
    pdir, cdir = tmp / "pred", tmp / "cal"
    pdir.mkdir()
    for mid, rows in preds.items():
        pprov = Provenance(digitizer_commit=DIG, renderer_version="1.1", split_hash=split.hash)
        for sp in ("calib", "test"):
            save_predictions([r for r in rows if r.split == sp], pdir / f"{sp}_{mid}.parquet", pprov)
        assert C3.run(str(pdir / f"calib_{mid}.parquet"), str(tmp / "labels.parquet"), str(tmp / "splits.json"),
                      str(cdir / f"{mid}.json")) == 0
    return {"labels": tmp / "labels.parquet", "pred": pdir, "cal": cdir, "splits": tmp / "splits.json"}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("e2")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("ECGQG_LOGS", str(tmp / "logs"))
        return _world(tmp)


def _args(w: dict[str, Path], out: Path, cals: list[str] | None = None) -> list[str]:
    cals = cals or [str(w["cal"] / "ens_t.json"), str(w["cal"] / "baseline1.json")]
    return ["evaluate", "--pred", str(w["pred"]), "--labels", str(w["labels"]), "--calibration", *cals,
            "--out", str(out)]


def test_cli_evaluate_writes_every_result_and_matches_hand_computation(world, tmp_path: Path) -> None:
    from ecgqg.cli import main

    out = tmp_path / "results"
    assert main(_args(world, out)) == 0
    m = json.loads((out / "metrics.json").read_text())
    assert m["model"] == "ens_t" and m["test"]["records"] == 30 and m["test"]["regions"] == 30 * 2 * 16
    for name in ("operating_points", "breakdown", "ranking", "localisation", "bound_coverage", "error_anatomy",
                 "runtime"):
        assert (out / "tables" / f"{name}.csv").exists()
    for f in ("fig1_yield_vs_tau.png", "fig2_far_realised_vs_target.png", "fig3_breakdown.png",
              "fig5_ablations.png", "fig6_pred_vs_true.png"):
        assert (out / "figures" / f).stat().st_size > 10_000
    assert (out / "report.md").read_text().startswith("# Evaluation of ens_t")
    assert "repair, overlays and consistency (no --cache/--index)" in " ".join(m["missing"])

    # the headline numbers, by hand from the test tables
    import pyarrow.parquet as pq

    lab = pq.read_table(world["labels"]).to_pandas()
    lab = lab[(lab.split == "test") & (lab.label_status == "ok")].set_index(["image_id", "region_id"])
    pred = pq.read_table(world["pred"] / "test_ens_t.parquet").to_pandas().set_index(["image_id", "region_id"])
    j = lab.join(pred[["u"]])
    op = next(p for p in load_calibration(world["cal"] / "ens_t.json").operating_points if p.name == "headline")
    acc = j.u <= op.threshold_u
    hl = m["headline"]["model"]
    assert hl["test_accepted"] == int(acc.sum())
    assert hl["test_far"] == pytest.approx(float((j.error_mv[acc] > op.tau_mv).mean()))
    assert hl["far_lo"] <= hl["test_far"] <= hl["far_hi"]
    assert hl["yield_lo"] <= hl["test_yield"] <= hl["yield_hi"]
    from scipy.stats import spearmanr

    rk = next(r for r in m_tables(out, "ranking") if r["model"] == "ens_t" and r["subset"] == "all")
    assert float(rk["spearman"]) == pytest.approx(spearmanr(j.u, j.log_error).statistic, abs=1e-5)
    # the good scorer ranks better and accepts more than the noisy one, and the criteria say so
    c = m["success_criteria"]
    assert c["2_beats_both_baselines"]["met"] is True
    assert c["1_guarantee_holds"]["met"] == (hl["test_far"] <= 0.10)
    assert c["3_run_end_to_end_from_bundle"]["met"] is None
    # strict thresholds are evaluated beside the main ones
    assert m["headline"]["strict"]["units"] == "strict"
    # per-group rows: both acquisitions and every tag, plus untagged regions
    groups = {(r["group_kind"], r["group"]) for r in m_tables(out, "breakdown") if r["model"] == "ens_t"}
    assert {("acquisition", "scan"), ("acquisition", "photo"), ("artifact_tag", "(none)"),
            ("artifact_tag", "wrinkle"), ("artifact_tag", "mould")} <= groups


def m_tables(out: Path, name: str) -> list[dict[str, str]]:
    import csv

    with open(out / "tables" / f"{name}.csv") as fh:
        return list(csv.DictReader(fh))


def test_rerun_gives_the_same_digest(world, tmp_path: Path) -> None:
    from ecgqg.cli import main

    assert main(_args(world, tmp_path / "a")) == 0
    assert main(_args(world, tmp_path / "b")) == 0
    assert (tmp_path / "a" / "digest.txt").read_text() == (tmp_path / "b" / "digest.txt").read_text()
    for f in ("fig1_yield_vs_tau.png", "fig6_pred_vs_true.png"):
        assert (tmp_path / "a" / "figures" / f).read_bytes() == (tmp_path / "b" / "figures" / f).read_bytes()


def _fresh(world, tmp: Path) -> dict[str, Path]:
    import shutil

    d = tmp / "copy"
    shutil.copytree(world["pred"], d / "pred")
    shutil.copytree(world["cal"], d / "cal")
    return {**world, "pred": d / "pred", "cal": d / "cal"}


def test_refuses_predictions_outside_the_test_split(world, tmp_path: Path) -> None:
    from ecgqg.cli import main
    from ecgqg.contracts import load_predictions, read_provenance

    w = _fresh(world, tmp_path)
    p = w["pred"] / "test_ens_t.parquet"
    rows = load_predictions(p)
    rows[0] = rows[0].model_copy(update={"split": "calib"})
    save_predictions(rows, p, read_provenance(p))
    assert main(_args(w, tmp_path / "out")) == 2
    assert not (tmp_path / "out" / "metrics.json").exists()


def test_refuses_predictions_that_miss_a_region(world, tmp_path: Path) -> None:
    from ecgqg.cli import main
    from ecgqg.contracts import load_predictions, read_provenance

    w = _fresh(world, tmp_path)
    p = w["pred"] / "test_baseline1.parquet"
    save_predictions(load_predictions(p)[1:], p, read_provenance(p))
    assert main(_args(w, tmp_path / "out")) == 2


def test_refuses_another_split_file_or_an_unknown_calibrated_scorer(world, tmp_path: Path) -> None:
    from ecgqg.cli import main
    from ecgqg.contracts import load_predictions, read_provenance

    w = _fresh(world, tmp_path)
    p = w["pred"] / "test_baseline1.parquet"
    save_predictions(load_predictions(p), p, read_provenance(p).model_copy(update={"split_hash": "0" * 64}))
    assert main(_args(w, tmp_path / "out")) == 2

    w = _fresh(world, tmp_path / "2")
    (w["pred"] / "test_baseline1.parquet").unlink()
    assert main(_args(w, tmp_path / "out2")) == 2                 # baseline1 is calibrated but has no test table


def test_bootstrap_resamples_records() -> None:
    rec = np.repeat(np.arange(50), 16)
    b = E2.Bootstrap(rec, n_boot=200)
    assert b.W.shape == (200, 50) and (b.W.sum(1) == 50).all()
    # a quantity constant within records but different between them varies across draws;
    # one that is the same everywhere does not
    lo, hi = b.ratio_ci(rec % 2 == 0, np.ones(len(rec), bool))
    assert lo < 0.5 < hi
    assert b.ratio_ci(np.ones(len(rec), bool), np.ones(len(rec), bool)) == (1.0, 1.0)


def test_anatomy_classes_follow_the_contract_and_the_shape_check() -> None:
    class T:
        gain = np.array([1.2, 1.0, 1.0, 0.7])
        shift_ms = np.array([0.0, 40.0, 0.0, -40.0])

    cls = E2.anatomy_classes(T, pearson=np.array([0.99, 0.99, 0.5, 0.3]))
    assert list(cls["contract"]) == ["scale", "timing", "shape", "scale"]
    assert list(cls["shape_checked"]) == ["scale", "timing", "shape", "timing"]


def test_accept_none_accepts_nothing() -> None:
    class Op:
        accept_none, threshold_u = True, -math.inf

    assert not E2.accepted_at(np.array([-9.0, 0.0]), Op).any()
