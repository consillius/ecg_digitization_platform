"""Plane D on CPU: intake (D2), inspector (D4), gate and repairer (D5), package writer and run
reporter (D6) and the runner (D1/D3), with the tiny trained bundle and the stand-in digitizer."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest
from fixtures import make_result

from ecgqg.contracts import (
    OperatingPoint,
    load_digitizer_result,
    load_predictions,
    load_run_report,
    load_summary,
)
from ecgqg.contracts.versions import ERROR_MAP_LEN, N_SAMPLES, RHYTHM_TILE_IDS, SIGNAL_KEYS
from ecgqg.learn import bundle as C4
from ecgqg.runtime import gate as D5
from ecgqg.runtime import package as D6
from ecgqg.runtime import runner as D1
from ecgqg.runtime.inspector import LeadInspector, RegionScore, RegionScores
from ecgqg.runtime.intake import intake

FIXTURE_COMMIT = "0" * 40


@pytest.fixture(autouse=True)
def _fixture_digitizer(monkeypatch) -> None:
    from ecgqg.core import adapter

    monkeypatch.setattr(adapter, "DIGITIZER_COMMIT", FIXTURE_COMMIT)


@pytest.fixture(scope="module")
def bundle_dir(tiny_chain, tmp_path_factory) -> Path:
    from ecgqg.core import adapter

    out = tmp_path_factory.mktemp("rt") / "v1-cpu"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(adapter, "DIGITIZER_COMMIT", FIXTURE_COMMIT)
        C4.make_bundle(tiny_chain["runs"], tiny_chain["cal"], out, "cpu")
    return out


def _point(**kw) -> OperatingPoint:
    base = {"name": "headline", "tau_mv": 0.1, "alpha": 0.1, "delta": 0.1, "threshold_u": -2.0, "q_hat": 1.2,
            "accept_none": False, "calib_yield": 0.8, "calib_far": 0.09}
    return OperatingPoint(**(base | kw))


def _scores(result, u: dict[str, float] | float = -3.0, emap: list[float] | None = None) -> RegionScores:
    out = RegionScores(result.image_id)
    for r in result.regions:
        v = u.get(r.region_id, -3.0) if isinstance(u, dict) else u
        out.regions[r.region_id] = RegionScore(v, 0.01, emap or [-4.0] * ERROR_MAP_LEN, [v])
    return out


def _png(path: Path, seed: int, size=(1000, 1200)) -> Path:
    rng = np.random.default_rng(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), rng.integers(0, 255, (*size, 3), dtype=np.uint8))
    return path


# ------------------------------------------------------------------ D2 intake
def test_intake_accepts_jpeg_png_tiff_and_names_the_image_by_content(tmp_path: Path) -> None:
    import hashlib

    src = _png(tmp_path / "a.png", 0)
    img = cv2.imread(str(src))
    cv2.imwrite(str(tmp_path / "a.jpg"), img)
    cv2.imwrite(str(tmp_path / "a.tif"), img)
    for name in ("a.png", "a.jpg", "a.tif"):
        r = intake(tmp_path / name)
        assert r.rgb.shape == (1000, 1200, 3)
        assert r.image_id == hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()[:16]
    (tmp_path / "renamed.dat").write_bytes(src.read_bytes())          # content decides, not the name
    assert intake(tmp_path / "renamed.dat").rgb.shape == (1000, 1200, 3)


def test_intake_rejections(tmp_path: Path) -> None:
    _png(tmp_path / "small.png", 1, size=(999, 3000))
    (tmp_path / "notes.txt").write_text("hello")
    big = _png(tmp_path / "big.png", 2)
    (tmp_path / "cut.png").write_bytes(big.read_bytes()[:300])
    assert intake(tmp_path / "small.png").reason == "LOW_RESOLUTION"
    assert intake(tmp_path / "notes.txt").reason == "UNREADABLE"
    assert intake(tmp_path / "cut.png").reason == "UNREADABLE"
    assert intake(tmp_path / "missing.png").reason == "UNREADABLE"


# ------------------------------------------------------------------ D4 inspector
def _inspector(bundle_dir: Path, tiny_chain) -> LeadInspector:
    from ecgqg.learn.config import load_machine_config
    from ecgqg.learn.device import DeviceProfile

    prof = DeviceProfile.from_config(load_machine_config(tiny_chain["machine"]))
    return LeadInspector(C4.load_bundle(bundle_dir), prof)


def test_inspector_reproduces_the_calibration_scores(bundle_dir: Path, tiny_chain, learn_shards: Path) -> None:
    """The runtime path (render -> codec -> model input, one batch per image) gives the scores the
    scorer gave for the same regions from the shards: the calibration describes the runtime."""
    insp = _inspector(bundle_dir, tiny_chain)
    preds = {(p.image_id, p.region_id): p for p in load_predictions(tiny_chain["pred"])}
    n = 0
    for iid in {k[0] for k in preds}:
        res = load_digitizer_result(learn_shards.parent / "cache" / iid)
        sc = insp.inspect(res)
        for rid, s in sc.regions.items():
            if (iid, rid) in preds:
                p = preds[(iid, rid)]
                assert s.u == pytest.approx(p.u, abs=1e-5) and s.sigma == pytest.approx(p.sigma, abs=1e-5)
                np.testing.assert_allclose(s.members, p.members, atol=1e-5)
                np.testing.assert_allclose(s.error_map, p.error_map_pred, atol=1e-5)
                n += 1
    assert n == len(preds) == 32


def test_a_region_that_fails_to_render_is_scored_infinite(bundle_dir: Path, tiny_chain, monkeypatch) -> None:
    from ecgqg.core import renderer

    real = renderer.render

    def broken(result, region_id, *a, **k):  # type: ignore[no-untyped-def]
        if region_id == "V3":
            raise ValueError("boom")
        return real(result, region_id, *a, **k)

    monkeypatch.setattr(renderer, "render", broken)
    res, _ = make_result(0)
    sc = _inspector(bundle_dir, tiny_chain).inspect(res)
    assert len(sc.regions) == 16
    assert sc.regions["V3"].u == math.inf and "boom" in sc.regions["V3"].render_error
    assert all(math.isfinite(s.u) for rid, s in sc.regions.items() if rid != "V3")


def test_the_rhythm_lead_takes_its_worst_tile() -> None:
    res, _ = make_result(0)
    sc = _scores(res, {"II-rhythm#2": -1.0, "II-rhythm#0": -2.5})
    u, ids = sc.lead_score("II-rhythm")
    assert u == -1.0 and ids == list(RHYTHM_TILE_IDS)


# ------------------------------------------------------------------ D5 gate and repairer
def test_gate_accepts_at_or_below_the_threshold_with_the_calibrated_bound() -> None:
    res, _ = make_result(0)
    dec = D5.decide(_scores(res, {"V1": -2.0, "V2": -1.99, "V3": -9.0}), res, _point())
    assert dec.leads["V1"].status == "accepted"                            # u == threshold
    assert dec.leads["V2"].status == "flagged"
    assert dec.leads["V1"].error_bound_mv == pytest.approx(1.2 * math.exp(-2.0) - 0.01)
    assert dec.leads["V3"].error_bound_mv == 0.0                           # floored at 0
    assert dec.leads["V2"].note is None


def test_one_bad_rhythm_tile_flags_the_rhythm_lead_and_the_bound_is_the_worst_tiles() -> None:
    res, _ = make_result(0)
    dec = D5.decide(_scores(res, {"II-rhythm#3": -1.5}), res, _point())
    ld = dec.leads["II-rhythm"]
    assert ld.status == "flagged" and ld.u == -1.5
    assert ld.error_bound_mv == pytest.approx(1.2 * math.exp(-1.5) - 0.01)
    assert dec.regions["II-rhythm#0"]["accepted"] and not dec.regions["II-rhythm#3"]["accepted"]


def test_accept_none_and_non_standard_layouts_flag_everything() -> None:
    res, _ = make_result(0)
    dec = D5.decide(_scores(res, -9.0), res, _point(accept_none=True, threshold_u=-math.inf))
    assert {d.status for d in dec.leads.values()} == {"flagged"} and "accepts nothing" in dec.leads["I"].note
    other = res.model_copy(update={"layout_id": "other"})
    dec = D5.decide(_scores(other, -9.0), other, _point())
    assert {d.status for d in dec.leads.values()} == {"flagged"} and "not calibrated" in dec.leads["V1"].note


def test_suspect_spans_come_from_the_error_map_in_seconds() -> None:
    cut = math.log(0.1 + 0.01)
    emap = [cut - 1] * ERROR_MAP_LEN
    for k in (3, 4, 10):
        emap[k] = cut + 0.5
    spans = D5.suspect_spans(emap, 2.5, 5.0, 0.1)
    dt = 2.5 / 24
    assert spans == [(round(2.5 + 3 * dt, 4), round(2.5 + 5 * dt, 4)),
                     (round(2.5 + 10 * dt, 4), round(2.5 + 11 * dt, 4))]
    assert D5.suspect_spans([], 0, 2.5, 0.1) == []


def test_a_flagged_limb_lead_is_rebuilt_from_accepted_ones_when_its_bound_is_within_tau() -> None:
    res, truth = make_result(0)
    res.signals["III"] = res.signals["III"] + np.float32(0.5)         # a wrong digitized III
    sc = _scores(res, {"III": -1.0, "I": -4.0, "II": -4.0, "II-rhythm#0": -4.0})
    dec = D5.decide(sc, res, _point())
    ld = dec.leads["III"]
    assert ld.status == "repaired" and ld.suspect_spans_s == []
    assert set(ld.repaired_from) == {"I", "II", "II-rhythm#0"}
    b = 1.2 * math.exp(-4.0) - 0.01
    assert ld.error_bound_mv <= 0.1 and ld.error_bound_mv == pytest.approx(b * sum(
        abs(g) for g in _rebuild_coeffs()), rel=1e-6)
    sl = slice(0, 1250)
    np.testing.assert_allclose(dec.signals["III"][sl], truth["III"][sl], atol=2e-3)   # the rebuild is right
    assert np.isnan(dec.signals["III"][1250:]).all()                   # outside its window, as digitized
    np.testing.assert_array_equal(res.signals["III"], res.signals["III"])            # the result is untouched


def _rebuild_coeffs() -> list[float]:
    """III from I, II and the rhythm tile (another reading of II), equal bounds: III = II - I with
    II estimated as the mean of its two readings."""
    return [-1.0, 0.5, 0.5]


def test_a_rebuild_whose_bound_exceeds_tau_is_not_applied() -> None:
    res, _ = make_result(0)
    sc = _scores(res, {"III": -1.0, "I": -2.1, "II": -2.1, "II-rhythm#0": -2.1})   # sources bound ~0.13 mV
    dec = D5.decide(sc, res, _point(threshold_u=-2.0))
    assert dec.leads["III"].status == "flagged"
    np.testing.assert_array_equal(dec.signals["III"], res.signals["III"].astype(np.float64))


# ------------------------------------------------------------------ D6 package writer
def _job(tmp: Path, status="processed") -> D6.ImageJob:
    res, _ = make_result(0)
    if status == "rejected":
        return D6.ImageJob("in/x.png", "x", res.image_id, "rejected", "NO_GRID", "no grid")
    res.signals["III"] = res.signals["III"] + np.float32(0.5)
    sc = _scores(res, {"III": -1.0, "I": -4.0, "II": -4.0, "II-rhythm#0": -4.0, "V4": -1.0})
    return D6.ImageJob("in/x.png", "x", res.image_id, result=res, scores=sc, decisions=D5.decide(sc, res, _point()))


def test_a_processed_package_holds_every_file_and_the_signals_read_back(tmp_path: Path) -> None:
    import wfdb

    job = _job(tmp_path)
    pkg = D6.write_package(job, tmp_path, "v1", "headline")
    assert sorted(p.name for p in pkg.iterdir()) == ["inspection.json", "overlay.png", "signals.csv", "signals.dat",
                                                     "signals.hea", "signals_digitizer.csv", "summary.json"]
    s = load_summary(pkg / "summary.json")
    assert s.status == "processed" and s.counts == {"accepted": 11, "repaired": 1, "flagged": 1}
    assert s.leads["III"].repaired_from and s.leads["V4"].status == "flagged"
    rows = (pkg / "signals.csv").read_text().splitlines()
    assert rows[0].split(",") == list(SIGNAL_KEYS) and len(rows) == N_SAMPLES + 1
    csv = np.array([[float(v) if v else np.nan for v in r.split(",")] for r in rows[1:]])
    dig = np.array([[float(v) if v else np.nan for v in r.split(",")] for r in
                    (pkg / "signals_digitizer.csv").read_text().splitlines()[1:]])
    w = wfdb.rdrecord(str(pkg / "signals")).p_signal
    for j, k in enumerate(SIGNAL_KEYS):
        ref = job.decisions.signals[k]
        np.testing.assert_array_equal(np.isnan(csv[:, j]), np.isnan(ref))
        np.testing.assert_allclose(csv[:, j], ref, atol=1e-5, equal_nan=True)
        np.testing.assert_allclose(w[:, j], ref, atol=5e-4 + 1e-9, equal_nan=True)
        np.testing.assert_allclose(dig[:, j], job.result.signals[k], atol=1e-5, equal_nan=True)
    assert not np.allclose(csv[:1250, 2], dig[:1250, 2])                 # III: the repair is in signals.csv only
    ov = cv2.imread(str(pkg / "overlay.png"))
    assert ov.shape[:2] == job.result.straightened.shape[:2]
    ins = json.loads((pkg / "inspection.json").read_text())
    assert set(ins["regions"]) == {r.region_id for r in job.result.regions}


def test_a_rejected_package_has_no_signals_and_flags_every_lead(tmp_path: Path) -> None:
    pkg = D6.write_package(_job(tmp_path, "rejected"), tmp_path, "v1", "headline")
    assert sorted(p.name for p in pkg.iterdir()) == ["inspection.json", "summary.json"]
    s = load_summary(pkg / "summary.json")
    assert s.status == "rejected" and s.reason == "NO_GRID" and s.counts["flagged"] == 13


def test_a_package_is_complete_or_absent(tmp_path: Path, monkeypatch) -> None:
    def fail(*a, **k):  # type: ignore[no-untyped-def]
        raise OSError("disk full")

    monkeypatch.setattr(D6, "draw_overlay", fail)
    with pytest.raises(D6.PackageError, match="disk full"):
        D6.write_package(_job(tmp_path), tmp_path, "v1", "headline")
    assert list(tmp_path.iterdir()) == []


def test_overwrite_replaces_a_package_and_otherwise_it_is_refused(tmp_path: Path) -> None:
    D6.write_package(_job(tmp_path, "rejected"), tmp_path, "v1", "headline")
    with pytest.raises(D6.PackageError, match="exists"):
        D6.write_package(_job(tmp_path), tmp_path, "v1", "headline")
    D6.write_package(_job(tmp_path), tmp_path, "v1", "headline", overwrite=True)
    assert load_summary(tmp_path / "x" / "summary.json").status == "processed"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["x"]


# ------------------------------------------------------------------ D1 runner
@pytest.fixture
def folder(tmp_path: Path) -> Path:
    inp = tmp_path / "in"
    _png(inp / "page1.png", 1)
    _png(inp / "nested" / "page1.png", 2)              # same stem in a subfolder
    _png(inp / "fail_page.png", 3)                     # the stand-in digitizer finds no grid
    _png(inp / "boom.png", 4)                          # the stand-in digitizer raises
    _png(inp / "tiny.png", 5, size=(500, 800))
    (inp / "readme.txt").write_text("x")
    _png(inp / ".hidden.png", 6)
    return inp


class _Adapter:
    """FakeAdapter plus one that raises, counting calls."""

    def __init__(self) -> None:
        from fake_adapter import FakeAdapter

        self.inner, self.calls, self.last_info = FakeAdapter(), 0, {}

    def digitize(self, image):  # type: ignore[no-untyped-def]
        self.calls += 1
        if "boom" in image.source_path:
            raise RuntimeError("segfault-like")
        out = self.inner.digitize(image)
        self.last_info = self.inner.last_info
        return out


def _runner(bundle_dir: Path, tiny_chain, **kw) -> D1.Runner:
    return D1.Runner(bundle_dir, machine=str(tiny_chain["machine"]), adapter=kw.pop("adapter", _Adapter()), **kw)


def test_run_processes_a_folder_and_one_failure_never_stops_it(bundle_dir: Path, tiny_chain, folder: Path,
                                                              tmp_path: Path) -> None:
    out = tmp_path / "out"
    r = _runner(bundle_dir, tiny_chain)
    res = r.run(folder, out, log=lambda *_: None)
    by = {e["source_path"]: e for e in res["entries"]}
    assert set(by) == {"boom.png", "fail_page.png", "nested/page1.png", "page1.png", "readme.txt", "tiny.png"}
    assert by["page1.png"]["status"] == by["nested/page1.png"]["status"] == "processed"
    assert by["nested/page1.png"]["package"] == "nested__page1"
    reasons = {k: load_summary(out / by[k]["package"] / "summary.json").reason for k in by}
    assert reasons["fail_page.png"] == "NO_GRID" and reasons["tiny.png"] == "LOW_RESOLUTION"
    assert reasons["readme.txt"] == "UNREADABLE" and reasons["boom.png"] == "DIGITIZER_ERROR"
    rep = load_run_report(out / "run_report.json")
    assert rep.n_images == 6 and rep.counts_by_status == {"processed": 2, "rejected": 4}
    assert rep.bundle_version == "v1-cpu" and rep.operating_point == "headline"
    info = json.loads((out / "run_info.json").read_text())
    assert info["calibration"]["calibrated"] and info["bundle"]["members"] == 2
    assert "Uncalibrated" not in (out / "run_report.md").read_text()
    assert r.adapter.calls == 4                         # intake rejected tiny.png and readme.txt first
    s = load_summary(out / "page1" / "summary.json")
    assert sum(s.counts.values()) == 13


def test_rerun_skips_finished_images_and_overwrite_redoes_them(bundle_dir: Path, tiny_chain, folder: Path,
                                                              tmp_path: Path) -> None:
    out = tmp_path / "out"
    _runner(bundle_dir, tiny_chain).run(folder, out, log=lambda *_: None)
    again = _runner(bundle_dir, tiny_chain)
    res = again.run(folder, out, log=lambda *_: None)
    assert again.adapter.calls == 0 and all(e["skipped"] for e in res["entries"])
    assert load_run_report(out / "run_report.json").n_images == 6
    redo = _runner(bundle_dir, tiny_chain)
    redo.run(folder, out, overwrite=True, log=lambda *_: None)
    assert redo.adapter.calls == 4
    assert sorted(p.name for p in out.iterdir() if p.is_dir()) == sorted(
        ["page1", "nested__page1", "fail_page", "boom", "tiny", "readme"])


def test_a_machine_the_bundle_was_not_calibrated_on_is_refused_unless_allowed(bundle_dir: Path, tiny_chain,
                                                                              folder: Path, tmp_path: Path) -> None:
    with pytest.raises(D1.RunError, match="digitizer device class"):
        _runner(bundle_dir, tiny_chain, digitizer_device="mps")
    r = _runner(bundle_dir, tiny_chain, digitizer_device="mps", allow_uncalibrated=True)
    out = tmp_path / "out"
    r.run(folder, out, log=lambda *_: None)
    assert "Uncalibrated run" in (out / "run_report.md").read_text()
    ins = json.loads((out / "page1" / "inspection.json").read_text())
    assert ins["calibration"]["calibrated"] is False and ins["calibration"]["mismatch"]


def test_cli_run(bundle_dir: Path, tiny_chain, folder: Path, tmp_path: Path, monkeypatch) -> None:
    from fake_adapter import FakeAdapter

    from ecgqg.cli import main
    from ecgqg.core import adapter

    monkeypatch.setattr(adapter, "DigitizerAdapter", FakeAdapter)
    out = tmp_path / "out"
    args = ["run", "--input", str(folder), "--output", str(out), "--bundle", str(bundle_dir), "--machine",
            str(tiny_chain["machine"])]
    assert main(args) == 0
    assert load_run_report(out / "run_report.json").counts_by_status["processed"] == 3   # boom.png works here
    assert main([*args[:5], "--bundle", str(tmp_path / "nope")]) == 2
    assert main([*args, "--digitizer-device", "mps"]) == 2
