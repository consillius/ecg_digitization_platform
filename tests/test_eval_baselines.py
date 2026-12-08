"""E1 baseline scorer: the features, the render-and-compare score, and the service end to end."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest
from fixtures import make_result
from test_build_labels import _write_case

from ecgqg.build import labels as B4
from ecgqg.contracts import load_labels, load_predictions, read_provenance, save_labels
from ecgqg.core.renderer import render
from ecgqg.eval import baselines as E1


def _lightgbm_loads() -> bool:
    try:
        import lightgbm  # noqa: F401
    except (ImportError, OSError):                 # macOS without libomp raises OSError
        return False
    return True


def _with_signal(res, region_id: str, f):  # type: ignore[no-untyped-def]
    from ecgqg.contracts.versions import region_signal_key

    out = res.model_copy()
    out.signals = {k: v.copy() for k, v in res.signals.items()}
    key = region_signal_key(region_id)
    sl = res.region(region_id).sample_slice(res.fs)
    out.signals[key][sl] = f(out.signals[key][sl]).astype(np.float32)
    return out


def test_features_of_an_exact_result_are_finite_and_clean() -> None:
    res, _ = make_result(3)
    li = render(res, "V2")
    f = E1.baseline1_features(res, li)
    assert set(f) == set(E1.FEATURES) and all(math.isfinite(v) for v in f.values())
    assert f["b1_gap"] < 0.05                     # the probability map follows the trace everywhere
    assert 0.0 < f["b1_jump_mm"] < 30.0 and f["b1_pad"] >= 0.0
    assert E1.baseline2_score(res, li) < math.log(0.2)


def test_render_and_compare_sees_a_trace_off_its_ink() -> None:
    res, _ = make_result(3)
    exact = E1.baseline2_score(res, render(res, "V2"))
    shifted = _with_signal(res, "V2", lambda v: v + 0.5)       # 5 mm above the printed trace
    gain = _with_signal(res, "V2", lambda v: v * 1.5)
    assert E1.baseline2_score(shifted, render(shifted, "V2")) > exact + 1.0
    assert E1.baseline2_score(gain, render(gain, "V2")) > exact
    lost = _with_signal(res, "V2", lambda v: v * np.nan)
    assert E1.baseline2_score(lost, render(lost, "V2")) == math.inf


def test_a_jump_in_the_trace_is_measured_in_mm() -> None:
    res, _ = make_result(3)
    sl = res.region("V2").sample_slice(res.fs)
    mid = (sl.stop - sl.start) // 2

    def step(v: np.ndarray) -> np.ndarray:
        v = v.copy()
        v[mid:] += 2.0                                          # a 2 mV step = 20 mm at 10 mm/mV
        return v

    jumped = _with_signal(res, "V2", step)
    assert E1.max_jump_mm(jumped, "V2") > 19.0 > E1.max_jump_mm(res, "V2")


def test_ink_mask_drops_red_and_dark_grids_and_keeps_the_trace() -> None:
    h, w = 384, 768
    img = np.full((h, w, 3), 245, np.uint8)
    for k in range(0, w, 30):
        img[:, k] = (230, 110, 110) if k % 150 else (90, 85, 80)           # red and dark grey lines
    for k in range(0, h, 30):
        img[k, :] = (230, 110, 110) if k % 150 else (90, 85, 80)
    xs = np.arange(40, w - 40)
    ys = (h / 2 + 60 * np.sin(xs / 25.0)).astype(np.int32)
    pts = np.stack([xs, ys], 1).reshape(-1, 1, 2)
    cv2.polylines(img, [pts], False, (20, 20, 20), 2)
    trace = np.zeros((h, w), np.uint8)
    cv2.polylines(trace, [pts], False, 1, 2)
    ink = E1.ink_mask(img)
    assert ink[trace > 0].mean() > 0.8                                  # the trace stays
    assert ink[trace == 0].mean() < 0.002                               # no grid line survives


def test_service_writes_both_baselines_per_split(tmp_path: Path) -> None:
    idx, spl, cache, _ = _write_case(tmp_path)
    labels = tmp_path / "labels.parquet"
    B4.run(str(cache), str(idx), str(spl), str(labels), workers=1)
    # the case is one record in calib; move the exact image to train so baseline 1 has data
    rows = [r.model_copy(update={"split": "train"}) if r.image_id == "a" * 16 else r for r in load_labels(labels)]
    save_labels(rows, labels, read_provenance(labels))
    out = tmp_path / "pred"
    rc = E1.run(labels, cache, out, splits=("calib", "test"), workers=1)
    report = json.loads((out / "baselines_report.json").read_text())
    ok = [r for r in rows if r.split == "calib" and r.label_status == "ok"]
    b2 = load_predictions(out / "calib_baseline2.parquet")
    assert {(p.image_id, p.region_id) for p in b2} == {(r.image_id, r.region_id) for r in ok}
    assert all(p.model_id == "baseline2" and p.members == [p.u] and p.sigma == 0.0 for p in b2)
    assert report["splits"]["calib"]["baseline2"]["n"] == len(ok) and "test" not in report["splits"]
    if _lightgbm_loads():
        assert rc == 0 and report["baseline1_problem"] is None
        b1 = load_predictions(out / "calib_baseline1.parquet")
        assert len(b1) == len(ok) and all(math.isfinite(p.u) for p in b1)
    else:
        assert rc == 1 and "LightGBM" in report["baseline1_problem"]
        assert not (out / "calib_baseline1.parquet").exists()
    # features are reused while the label table is unchanged
    mtime = (out / "baseline_features.parquet").stat().st_mtime_ns
    E1.run(labels, cache, out, splits=("calib",), workers=1)
    assert (out / "baseline_features.parquet").stat().st_mtime_ns == mtime


@pytest.mark.skipif(not _lightgbm_loads(), reason="LightGBM does not load here (macOS: brew install libomp)")
def test_baseline1_is_deterministic() -> None:
    rng = np.random.default_rng(0)
    n = 400
    train = {f: rng.normal(size=n) for f in E1.FEATURES}
    train["log_error"] = 0.8 * train["b1_jump_mm"] + 0.1 * rng.normal(size=n)
    x = np.stack([train[f] for f in E1.FEATURES], 1)
    a, b = E1.fit_baseline1(train, 2).predict(x), E1.fit_baseline1(train, 2).predict(x)
    assert np.array_equal(a, b)                    # LightGBM is deterministic per thread count
    assert np.corrcoef(a, train["log_error"])[0, 1] > 0.9
