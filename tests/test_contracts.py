"""A1 Contracts: every format validates on read and write; a malformed artifact raises
ContractError naming the file and the field."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from ecgqg.contracts import (
    BundleManifest,
    CalibrationFile,
    ContractError,
    DigitizerResult,
    ImageFailure,
    ImageSummary,
    LabelRow,
    LeadInput,
    PredictionRow,
    Provenance,
    SplitFile,
    load_calibration,
    load_digitizer_result,
    load_labels,
    load_manifest,
    load_predictions,
    load_splits,
    load_summary,
    save_calibration,
    save_digitizer_result,
    save_labels,
    save_manifest,
    save_predictions,
    save_splits,
    save_summary,
    sha256_file,
)
from ecgqg.contracts.versions import STANDARD_REGION_IDS


def _data(res: DigitizerResult) -> dict:
    return {n: getattr(res, n) for n in DigitizerResult.model_fields}


def _bad(res: DigitizerResult, field: str, **change) -> ContractError:
    data = _data(res)
    data.update(change)
    with pytest.raises(ContractError) as ei:
        DigitizerResult.checked(data)
    assert ei.value.field.split(".")[0] in (field, "<root>"), ei.value
    return ei.value


# ---------------------------------------------------------------- 4.1 digitizer result
def test_fixture_is_valid(fixture_result):
    res, _ = fixture_result
    assert len(res.regions) == 16
    assert sorted(res.signals) == sorted(list(res.signals))


@pytest.mark.parametrize("change,field,needle", [
    ({"image_id": "XYZ"}, "image_id", "hex"),
    ({"digitizer_commit": "abc"}, "digitizer_commit", "40-hex"),
    ({"layout_id": "3x4"}, "layout_id", "one of"),
    ({"px_per_mm": (-1.0, 8.0)}, "px_per_mm", "positive"),
    ({"mm_per_s": float("nan")}, "mm_per_s", "finite"),
    ({"fs": 1000}, "fs", "500"),
    ({"derived_fields": ["made_up"]}, "derived_fields", "unknown"),
    ({"straightened": np.zeros((10, 10), np.uint8)}, "straightened", "H x W x 3"),
])
def test_field_validation(fixture_result, change, field, needle):
    res, _ = fixture_result
    err = _bad(res, field, **change)
    assert needle in str(err)


def test_signals_need_exactly_13_keys(fixture_result):
    res, _ = fixture_result
    sig = dict(res.signals)
    del sig["V6"]
    assert "keys" in str(_bad(res, "signals", signals=sig))


def test_finite_sample_outside_window_is_refused(fixture_result):
    res, _ = fixture_result
    sig = {k: v.copy() for k, v in res.signals.items()}
    sig["V2"][100] = 0.5                       # V2 lives in 5.0-7.5 s
    assert "outside its window" in str(_bad(res, "signals", signals=sig))


def test_standard_layout_needs_all_16_regions(fixture_result):
    res, _ = fixture_result
    assert "standard layout" in str(_bad(res, "regions", regions=res.regions[:-1]))


def test_region_box_must_fit_image(fixture_result):
    res, _ = fixture_result
    regs = list(res.regions)
    r0 = regs[0].model_copy(update={"box": (0, 0, 10_000, 10)})
    regs[0] = r0
    assert "exceeds image" in str(_bad(res, "regions", regions=regs))


def test_trace_prob_shape_and_range(fixture_result):
    res, _ = fixture_result
    _bad(res, "trace_prob", trace_prob=np.zeros((5, 5), np.float16))
    tp = res.trace_prob.copy()
    tp[0, 0] = 2.0
    assert "[0, 1]" in str(_bad(res, "trace_prob", trace_prob=tp))


def test_cache_round_trip_is_exact(tmp_path, fixture_result):
    res, _ = fixture_result
    save_digitizer_result(res, tmp_path / "c")
    assert {p.name for p in (tmp_path / "c").iterdir()} == {"result.npz", "straightened.jpg", "meta.json"}
    back = load_digitizer_result(tmp_path / "c")
    first_jpeg = (tmp_path / "c" / "straightened.jpg").read_bytes()
    # a second round trip keeps the exact JPEG bytes (no re-encoding drift)
    save_digitizer_result(back, tmp_path / "d")
    assert (tmp_path / "d" / "straightened.jpg").read_bytes() == first_jpeg
    again = load_digitizer_result(tmp_path / "d")
    assert np.array_equal(again.straightened, back.straightened)
    assert again.regions == res.regions
    for k in res.signals:
        assert np.array_equal(again.signals[k], res.signals[k], equal_nan=True)
    assert np.array_equal(again.trace_prob, res.trace_prob)
    assert (again.px_per_mm, again.grid_origin, again.mm_per_s) == (res.px_per_mm, res.grid_origin, res.mm_per_s)


def test_tampered_cache_names_file_and_field(tmp_path, fixture_result):
    res, _ = fixture_result
    save_digitizer_result(res, tmp_path / "c")
    meta_path = tmp_path / "c" / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["schema_version"] = "0.9"
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ContractError) as ei:
        load_digitizer_result(tmp_path / "c")
    assert ei.value.field == "schema_version" and ei.value.file.endswith("meta.json")

    meta["schema_version"] = "1.0"
    meta["regions"][3]["t1"] = 99.0
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ContractError) as ei:
        load_digitizer_result(tmp_path / "c")
    assert "meta.json" in str(ei.value) and "window" in str(ei.value)


def test_invalid_result_is_never_written(tmp_path, fixture_result):
    res, _ = fixture_result
    bad = res.model_copy()
    object.__setattr__(bad, "fs", 250)        # bypass assignment validation
    with pytest.raises(ContractError):
        save_digitizer_result(bad, tmp_path / "c")
    assert not (tmp_path / "c" / "meta.json").exists()


def test_image_failure_reason_codes():
    ImageFailure(image_id="0" * 16, reason="TIMEOUT", message="x")
    with pytest.raises(ContractError):
        ImageFailure.checked({"image_id": "0" * 16, "reason": "OOPS", "message": ""})


# ---------------------------------------------------------------- 4.2 lead input
def test_lead_input_validation():
    t = np.zeros((6, 384, 768), np.uint8)
    LeadInput(tensor=t, region_id="V2", crop_box=(0, 0, 10, 10), scale=(1.0, 1.0), pad_fraction=0.0,
              has_trace_prob=False, renderer_version="1.0")
    with pytest.raises(ContractError):
        LeadInput.checked(dict(tensor=t[:5], region_id="V2", crop_box=(0, 0, 10, 10), scale=(1.0, 1.0),
                               pad_fraction=0.0, has_trace_prob=False, renderer_version="1.0"))
    t2 = t.copy()
    t2[5, 0, 0] = 9
    with pytest.raises(ContractError, match="channel 5"):
        LeadInput.checked(dict(tensor=t2, region_id="V2", crop_box=(0, 0, 10, 10), scale=(1.0, 1.0),
                               pad_fraction=0.0, has_trace_prob=False, renderer_version="1.0"))


# ---------------------------------------------------------------- 4.3 / 4.5 tables
def _label(**kw) -> dict:
    e = 0.05
    d = dict(image_id="a" * 16, record_id="ptbxl_1", split="train", region_id="II-rhythm#2", lead="II",
             source="ptbxl", acquisition="scan", artifact_tags=["stain"], error_mv=e,
             log_error=math.log(e + 0.01), error_map=[-3.0] * 24, best_shift_ms=4.0, gain=1.01,
             offset_mv=0.02, label_status="ok", reason=None)
    d.update(kw)
    return d


def test_label_rows_and_parquet_provenance(tmp_path):
    prov = Provenance(digitizer_commit="d" * 40, renderer_version="1.0", split_hash="s" * 64, code_commit="c")
    rows = [LabelRow.checked(_label()),
            LabelRow.checked(_label(region_id="V1", lead="V1", label_status="unlabelable", reason="no window",
                                    error_mv=float("nan"), log_error=float("nan"), error_map=[]))]
    save_labels(rows, tmp_path / "labels.parquet", prov)
    back = load_labels(tmp_path / "labels.parquet", expect=Provenance(split_hash="s" * 64))
    assert back[0] == rows[0] and back[1].label_status == "unlabelable"
    with pytest.raises(ContractError) as ei:
        load_labels(tmp_path / "labels.parquet", expect=Provenance(split_hash="other"))
    assert ei.value.field == "split_hash"
    with pytest.raises(ContractError, match="log_error"):
        LabelRow.checked(_label(log_error=0.0))
    with pytest.raises(ContractError, match="24"):
        LabelRow.checked(_label(error_map=[0.0] * 23))
    with pytest.raises(ContractError):
        LabelRow.checked(_label(region_id="V1", lead="V2"))


def test_prediction_rows(tmp_path):
    prov = Provenance(renderer_version="1.0")
    rows = [PredictionRow(image_id="a" * 16, region_id="V3", split="calib", model_id="ens_v1", u=-1.2,
                          sigma=0.1, error_map_pred=[-2.0] * 24, members=[-1.1, -1.3]),
            PredictionRow(image_id="a" * 16, region_id="V4", split="calib", model_id="baseline2",
                          u=float("inf"), sigma=0.0, error_map_pred=[], members=[float("inf")])]
    save_predictions(rows, tmp_path / "p.parquet", prov)
    assert load_predictions(tmp_path / "p.parquet")[1].u == float("inf")
    with pytest.raises(ContractError, match="label_row"):
        load_labels(tmp_path / "p.parquet")
    with pytest.raises(ContractError):
        PredictionRow.checked(dict(rows[0].model_dump(), u=float("nan")))


# ---------------------------------------------------------------- 4.4 split file
def test_split_file(tmp_path):
    s = SplitFile.build({"r1": "train", "r2": "calib", "r3": "test", "r4": "val"}, seed=17)
    save_splits(s, tmp_path / "splits.json")
    assert load_splits(tmp_path / "splits.json", expect_hash=s.hash) == s
    with pytest.raises(ContractError) as ei:
        load_splits(tmp_path / "splits.json", expect_hash="0" * 64)
    assert ei.value.field == "hash"
    data = json.loads((tmp_path / "splits.json").read_text())
    data["records"]["r1"] = "test"                     # moved a record without rehashing
    (tmp_path / "splits.json").write_text(json.dumps(data))
    with pytest.raises(ContractError, match="hash"):
        load_splits(tmp_path / "splits.json")


# ---------------------------------------------------------------- 4.6 calibration / bundle
def test_calibration_and_manifest(tmp_path):
    cal = CalibrationFile.checked({
        "schema_version": "1.0", "model_id": "ens_v1", "digitizer_commit": "d" * 40, "renderer_version": "1.0",
        "split_hash": "s" * 64, "n_calib_regions": 85000,
        "operating_points": [{"name": "headline", "tau_mv": 0.1, "alpha": 0.1, "delta": 0.1,
                              "threshold_u": -1.5, "q_hat": 1.8, "accept_none": False,
                              "calib_yield": 0.7, "calib_far": 0.08}]})
    save_calibration(cal, tmp_path / "calibration.json")
    assert load_calibration(tmp_path / "calibration.json").point("headline").threshold_u == -1.5
    with pytest.raises(ContractError):
        CalibrationFile.checked(dict(cal.model_dump(), operating_points=[]))

    m = BundleManifest(schema_version="1.0", bundle_version="v1", digitizer_commit="d" * 40,
                       digitizer_weights_sha256={"unet.pt": "x"}, renderer_version="1.0", split_hash="s" * 64,
                       created_at="2026-12-06T00:00:00Z",
                       files={"calibration.json": sha256_file(tmp_path / "calibration.json")})
    save_manifest(m, tmp_path / "manifest.json")
    load_manifest(tmp_path / "manifest.json")
    (tmp_path / "calibration.json").write_text("{}")
    with pytest.raises(ContractError, match="sha256"):
        load_manifest(tmp_path / "manifest.json")


# ---------------------------------------------------------------- 4.7 output
def test_image_summary(tmp_path):
    leads = {"V2": {"status": "flagged", "u": -1.2, "error_bound_mv": 0.31, "suspect_spans_s": [[5.9, 6.3]],
                    "repaired_from": None},
             "I": {"status": "repaired", "u": -1.6, "error_bound_mv": 0.08, "suspect_spans_s": [],
                   "repaired_from": ["II", "III"]}}
    s = ImageSummary.checked({"image_id": "9f2c41ab07d3e5c1", "source_path": "in/a.jpg", "bundle_version": "v1",
                              "operating_point": "headline", "status": "processed", "leads": leads,
                              "counts": {"accepted": 0, "repaired": 1, "flagged": 1}})
    save_summary(s, tmp_path / "summary.json")
    assert load_summary(tmp_path / "summary.json") == s
    with pytest.raises(ContractError, match="counts"):
        ImageSummary.checked(dict(s.model_dump(), counts={"accepted": 2, "repaired": 1, "flagged": 1}))
    with pytest.raises(ContractError, match="reason"):
        ImageSummary.checked(dict(s.model_dump(), status="rejected"))


def test_region_ids_constant():
    assert len(STANDARD_REGION_IDS) == 16 and STANDARD_REGION_IDS[-1] == "II-rhythm#3"
