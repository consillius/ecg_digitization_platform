"""B4 label builder: the section 6.2 error on synthetic cases with known answers, and the
whole label table built from cache entries with known truth."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from build_helpers import write_truth
from fixtures import make_result, true_signals

from ecgqg.build import labels as B4
from ecgqg.contracts import (
    ImageFailure,
    IndexRow,
    Provenance,
    SplitFile,
    load_label_diag,
    load_labels,
    read_provenance,
    save_digitizer_result,
    save_image_failure,
    save_index,
    save_splits,
)
from ecgqg.contracts.versions import ERROR_MAP_LEN, STANDARD_REGION_IDS

S0, S1 = 2500, 3750                      # second column window, 2.5-5 s


@pytest.fixture(scope="module")
def x() -> np.ndarray:
    return true_signals(3)["II"].astype(np.float64)


def _err(xhat: np.ndarray, x: np.ndarray) -> dict:
    out = B4.region_error(xhat, x, S0, S1)
    assert out is not None
    return out


def test_exact_copy_scores_zero(x: np.ndarray) -> None:
    out = _err(x.copy(), x)
    assert out["e"] < 1e-12 and out["delta"] == 0 and abs(out["gain"] - 1) < 1e-9


def test_gain_error_of_ten_percent(x: np.ndarray) -> None:
    out = _err(1.1 * x, x)
    expected = 0.1 * np.std(x[S0:S1])                      # RMS of 0.1 x about its mean
    assert out["e"] == pytest.approx(expected, rel=1e-9)
    assert out["delta"] == 0 and out["gain"] == pytest.approx(1.1, rel=1e-9)


def test_shift_of_30_ms_is_tolerated(x: np.ndarray) -> None:
    xhat = np.roll(x, -15)                                 # x̂_t = x_{t+15}: drawn 30 ms early
    out = _err(xhat, x)
    assert out["e"] < 1e-12 and out["delta"] == 15                 # 15 samples = 30 ms


def test_shift_of_60_ms_is_not(x: np.ndarray) -> None:
    out = _err(np.roll(x, -30), x)
    assert out["delta"] in (20, 19) and out["e"] > 0.01


def test_offset_is_free_and_reported(x: np.ndarray) -> None:
    out = _err(x + 0.37, x)
    assert out["e"] < 1e-12 and out["c"] == pytest.approx(0.37)


def test_gap_counts_as_a_flat_line(x: np.ndarray) -> None:
    xhat = x.copy()
    xhat[S0 + 400:S0 + 700] = np.nan
    out = _err(xhat, x)
    # the best δ = 0 residual is -x over the gap, shifted by the free offset
    d = np.where(np.isnan(xhat[S0:S1]), -x[S0:S1], 0.0)
    assert out["e"] <= np.std(d) + 1e-12 and out["e"] > 0.5 * np.std(d)
    assert out["gap_fraction"] == pytest.approx(300 / 1250)
    full_gap = _err(np.full_like(x, np.nan), x)
    # a flat line: the shift search still picks the quietest +-40 ms window of the truth
    flat = min(np.std(x[S0 + d:S1 + d]) for d in range(-20, 21))
    assert full_gap["e"] == pytest.approx(flat, rel=1e-9)


def test_error_map_is_consistent_with_the_scalar(x: np.ndarray) -> None:
    rng = np.random.default_rng(0)
    xhat = x + rng.normal(0, 0.03, len(x))
    xhat[S0 + 900:S0 + 1000] += 0.8                        # a local failure in slices 17-19
    out = _err(xhat, x)
    emap = np.asarray(out["map"])
    assert len(emap) == ERROR_MAP_LEN
    n = S1 - S0
    sizes = np.diff(np.round(np.arange(ERROR_MAP_LEN + 1) * n / ERROR_MAP_LEN))
    assert math.sqrt(float((emap ** 2 * sizes).sum() / sizes.sum())) == pytest.approx(out["e"], rel=1e-9)
    assert set(np.argsort(emap)[-2:]) <= {17, 18, 19}


def test_window_at_the_record_edge_uses_existing_truth_only(x: np.ndarray) -> None:
    xhat = np.roll(x, 10)                                  # x̂_t = x_{t-10}: needs truth before t = 0
    out = B4.region_error(xhat, x, 0, 1250)
    assert out is not None and out["delta"] == -10 and out["e"] < 1e-12 and out["n_pairs"] == 1240


# ------------------------------------------------------------------ the table
def _write_case(tmp: Path) -> tuple[Path, Path, Path, dict]:
    """Three images of one record: exact, one with errors injected, one digitizer failure."""
    res, truth = make_result(7)
    rid = "D0_000777"
    write_truth(tmp / "db" / "D0" / rid, rid, truth)
    cache = tmp / "cache"
    exact = res.model_copy()
    exact.image_id = "a" * 16
    save_digitizer_result(exact, cache / exact.image_id)
    bad = res.model_copy()
    bad.image_id = "b" * 16
    sig = {k: v.copy() for k, v in res.signals.items()}
    sig["V2"] = sig["V2"] * np.float32(1.1)                # 10 % gain error on V2
    sig["aVL"] = np.where(np.isfinite(sig["aVL"]), np.nan, np.nan).astype(np.float32)  # aVL lost entirely
    bad.signals = sig
    save_digitizer_result(bad, cache / bad.image_id)
    save_image_failure(ImageFailure(image_id="c" * 16, reason="NO_GRID", message="x"), cache / ("c" * 16) /
                       "failure.json")
    rows = [IndexRow(image_id=i * 16, record_id=rid, group="D0", source="ptbxl", variant=v,
                     path=f"D0/{rid}/{rid}_{v}.png", truth_path=f"D0/{rid}/{rid}.hea", acquisition="scan",
                     artifact_tags=["mould"] if v == "12" else [], layout="standard", width=10, height=10, n_bytes=1,
                     truth_fs=500, truth_seconds=10.0, truth_limb_dev_mv=0.0)
            for i, v in (("a", "04"), ("b", "12"), ("c", "13"), ("d", "05"))]   # "d" is not digitized yet
    save_index(rows, tmp / "index.parquet", Provenance())
    (tmp / "index.parquet.stamp.json").write_text(f'{{"inputs": {{"dataset_root": "{tmp / "db"}"}}}}')
    save_splits(SplitFile.build({rid: "calib"}, 17), tmp / "splits.json")
    return tmp / "index.parquet", tmp / "splits.json", cache, truth


def test_label_table_end_to_end(tmp_path: Path) -> None:
    idx, spl, cache, truth = _write_case(tmp_path)
    out = tmp_path / "labels.parquet"
    assert B4.run(str(cache), str(idx), str(spl), str(out), workers=1) == 0
    rows = load_labels(out)
    assert len(rows) == 48                                  # 3 digitized images x 16; "d" is pending
    by = {(r.image_id, r.region_id): r for r in rows}
    for rid in STANDARD_REGION_IDS:
        r = by[("a" * 16, rid)]
        assert r.label_status == "ok" and r.error_mv < 0.002 and r.split == "calib"   # WFDB 1 µV quantisation
        f = by[("c" * 16, rid)]
        assert f.label_status == "unlabelable" and f.reason == "image_failed:NO_GRID"
    v2 = by[("b" * 16, "V2")]
    assert v2.error_mv == pytest.approx(0.1 * np.std(truth["V2"][2500:3750]), rel=0.02)
    assert v2.gain == pytest.approx(1.1, rel=0.01) and v2.artifact_tags == ["mould"]
    avl = by[("b" * 16, "aVL")]
    flat = min(np.std(truth["aVL"][1250 + d:2500 + d]) for d in range(-20, 21))
    assert avl.error_mv == pytest.approx(flat, rel=0.01)
    assert by[("b" * 16, "V3")].error_mv < 0.002
    prov = read_provenance(out)
    assert prov.split_hash and prov.digitizer_commit == "0" * 40
    diags = load_label_diag(tmp_path / "label_diagnostics.parquet")
    assert len(diags) == 32 and max(d.gap_fraction for d in diags) == 1.0
    # deterministic: a forced rebuild writes the same rows
    assert B4.run(str(cache), str(idx), str(spl), str(out), workers=2, force=True) == 0
    again = load_labels(out)
    assert [r.model_dump_json() for r in again] == [r.model_dump_json() for r in rows]
