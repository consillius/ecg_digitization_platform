"""C4 bundle packager: the chain C1 -> C2 -> C3 -> C4 on CPU with the tiny trained members, the
bundle's self-sufficiency, and the refusals of section 3 C4."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from ecgqg.contracts import load_calibration, load_predictions, save_calibration
from ecgqg.learn import bundle as C4
from ecgqg.learn import calibrate as C3
from ecgqg.learn import score as C2
from ecgqg.learn.data import EvalDataset, ShardSplit
from ecgqg.learn.model import Inspector

FIXTURE_COMMIT = "0" * 40          # the digitizer commit the fixture cache records


@pytest.fixture(autouse=True)
def _fixture_digitizer(monkeypatch) -> None:
    """The fixture's pages come from a stand-in digitizer; the bundle is checked against it."""
    from ecgqg.core import adapter

    monkeypatch.setattr(adapter, "DIGITIZER_COMMIT", FIXTURE_COMMIT)


@pytest.fixture(scope="module")
def chain(tiny_ensemble, learn_shards: Path, tmp_path_factory) -> dict[str, object]:
    """The two members' calibration scores and their calibration. The fixture has 32 regions, so the
    grid starts at 22 units: the fewest with which a set without bad regions passes at α = 0.1
    (0.9^22 < δ). The headline point then has a threshold; the α = 0.05 points stay accept_none."""
    runs, machine = tiny_ensemble
    root = tmp_path_factory.mktemp("chain")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("ECGQG_LOGS", str(root / "logs"))
        pred = root / "pred" / "calib_ens_t.parquet"
        assert C2.run([str(r) for r in runs], "calib", pred, str(learn_shards), str(machine), workers=0) == 0
        grid = root / "grid.yaml"
        g = C3.load_grid(C3.default_grid_file()).model_dump() | {"min_accept": 22}
        grid.write_text(yaml.safe_dump(g))
        cal = root / "cal" / "calibration.json"
        assert C3.run(str(pred), str(learn_shards.parent / "labels.parquet"),
                      str(learn_shards.parent / "splits.json"), str(cal), grid=str(grid)) == 0
    return {"runs": [str(r) for r in runs], "pred": pred, "cal": cal, "shards": learn_shards}


def _bundle(chain, out: Path, **kw) -> Path:
    return C4.make_bundle(chain["runs"], chain["cal"], out, kw.pop("digitizer_device", "cpu"), **kw)


def test_bundle_is_self_sufficient_and_reproduces_the_calibration_scores(chain, tmp_path: Path) -> None:
    out = _bundle(chain, tmp_path / "bundles" / "v1-cpu")
    shutil.copytree(out, tmp_path / "moved")              # nothing outside the directory is needed
    b = C4.load_bundle(tmp_path / "moved")
    assert b.version == "v1-cpu" and len(b.members) == 2
    assert b.calibration == load_calibration(chain["cal"])
    assert b.runtime["scorer"]["device_class"] == "cpu" and b.runtime["digitizer"]["device_class"] == "cpu"
    assert b.runtime["calibration_units"] == "regions" and b.point().name == "headline"
    assert set(b.manifest.files) == {"model/member_0.pt", "model/member_1.pt", "calibration.json",
                                     "calibration.report.json", "runtime.yaml"}
    # the bundled members, run over the calibration shards, give exactly the calibrated scores
    split = ShardSplit(chain["shards"], "calib", False)
    ds = EvalDataset(split, b.input)
    x = torch.stack([ds[i][0] for i in range(split.n)])
    us = []
    for m in b.members:
        net = Inspector(m["config"], pretrained=False)
        net.load_state_dict(m["state"])
        with torch.no_grad():
            us.append(net.eval()(x)[0].numpy())
    np.testing.assert_allclose(np.mean(us, axis=0), [r.u for r in load_predictions(chain["pred"])], atol=1e-5)


def test_the_headline_point_has_a_threshold(chain) -> None:
    cal = load_calibration(chain["cal"])
    assert not cal.point("headline").accept_none and cal.point("tau0.10_alpha0.05").accept_none


def test_a_bundle_for_another_digitizer_is_refused(chain, tmp_path: Path, monkeypatch) -> None:
    from ecgqg.core import adapter

    out = _bundle(chain, tmp_path / "b")
    monkeypatch.setattr(adapter, "DIGITIZER_COMMIT", "f" * 40)
    with pytest.raises(C4.BundleError, match="digitizer_commit"):
        C4.load_bundle(out)
    with pytest.raises(C4.BundleError, match="digitizer_commit"):
        _bundle(chain, tmp_path / "b2")


def test_device_mismatch_names_what_differs(chain, tmp_path: Path) -> None:
    b = C4.load_bundle(_bundle(chain, tmp_path / "b"))
    assert C4.device_mismatch(b, "cpu", b.runtime["scorer"]["amp_dtype"], "cpu") == []
    diff = C4.device_mismatch(b, "other", "bf16" if b.runtime["scorer"]["amp_dtype"] != "bf16" else "fp32", "x")
    assert len(diff) == 3 and diff[0].startswith("scorer device class")


def test_a_bundle_is_never_overwritten(chain, tmp_path: Path) -> None:
    out = _bundle(chain, tmp_path / "b")
    with pytest.raises(C4.BundleError, match="never overwritten"):
        _bundle(chain, out)


@pytest.mark.parametrize("target", ["calibration.json", "runtime.yaml", "model/member_1.pt"])
def test_a_changed_file_is_refused_at_load(chain, tmp_path: Path, target: str) -> None:
    out = _bundle(chain, tmp_path / "b")
    with open(out / target, "ab") as fh:
        fh.write(b" ")
    with pytest.raises(C4.BundleError, match="sha256 mismatch"):
        C4.load_bundle(out)


def test_runs_other_than_the_scored_ones_are_refused(chain, tmp_path: Path) -> None:
    with pytest.raises(C4.BundleError, match="not the weights"):
        C4.make_bundle(chain["runs"][:1], chain["cal"], tmp_path / "b", "cpu")
    assert not (tmp_path / "b").exists() and not list(tmp_path.glob(".b.tmp"))


def test_a_run_from_other_data_is_refused(chain, tmp_path: Path) -> None:
    ck = torch.load(Path(chain["runs"][1]) / "model.pt", map_location="cpu", weights_only=True)
    ck["provenance"]["split_hash"] = "0" * 64
    bad = tmp_path / "bad" / "model.pt"
    bad.parent.mkdir()
    torch.save(ck, bad)
    with pytest.raises(C4.BundleError, match="split_hash"):
        C4.make_bundle([chain["runs"][0], str(bad)], chain["cal"], tmp_path / "b", "cpu")


def _edited_calibration(chain, tmp_path: Path, fix_report: bool, **update) -> Path:
    d = tmp_path / "cal"
    d.mkdir()
    cal = load_calibration(chain["cal"]).model_copy(update=update)
    save_calibration(cal, d / "calibration.json")
    rep = json.loads((chain["cal"].parent / "calibration.json.report.json").read_text())
    if fix_report:
        from ecgqg.contracts import sha256_file

        rep["calibration_sha256"] = sha256_file(d / "calibration.json")
    (d / "calibration.json.report.json").write_text(json.dumps(rep))
    return d / "calibration.json"


def test_a_calibration_whose_report_belongs_to_another_file_is_refused(chain, tmp_path: Path) -> None:
    ops = [op.model_copy(update={"threshold_u": op.threshold_u + 1}) if not op.accept_none else op
           for op in load_calibration(chain["cal"]).operating_points]
    cal = _edited_calibration(chain, tmp_path, fix_report=False, operating_points=ops)
    with pytest.raises(C4.BundleError, match="another calibration.json"):
        C4.make_bundle(chain["runs"], cal, tmp_path / "b", "cpu")


@pytest.mark.parametrize("field,value,match", [("renderer_version", "0.9", "renderer_version"),
                                               ("model_id", "other", "expected 'other'")])
def test_a_calibration_for_other_code_or_another_model_is_refused(chain, tmp_path: Path, field, value,
                                                                   match) -> None:
    cal = _edited_calibration(chain, tmp_path, fix_report=True, **{field: value})
    with pytest.raises(C4.BundleError, match=match):
        C4.make_bundle(chain["runs"], cal, tmp_path / "b", "cpu")


def test_a_calibration_without_a_scorer_report_is_refused(chain, tmp_path: Path, learn_shards: Path) -> None:
    pred = tmp_path / "pred.parquet"
    shutil.copyfile(chain["pred"], pred)                  # the table without its scorer report
    cal = tmp_path / "calibration.json"
    grid = chain["cal"].parent.parent / "grid.yaml"
    assert C3.run(str(pred), str(learn_shards.parent / "labels.parquet"), str(learn_shards.parent / "splits.json"),
                  str(cal), grid=str(grid)) == 0
    with pytest.raises(C4.BundleError, match="no scorer report"):
        C4.make_bundle(chain["runs"], cal, tmp_path / "b", "cpu")


def test_cli_bundle(chain, tmp_path: Path) -> None:
    from ecgqg.cli import main

    out = tmp_path / "bundles" / "v9"
    args = ["bundle", "--runs", *chain["runs"], "--calibration", str(chain["cal"]), "--digitizer-device", "cpu",
            "--out", str(out)]
    assert main(args) == 0
    assert C4.load_bundle(out).runtime["digitizer"] == {"device_class": "cpu", "placement": "cpu", "timeout_s": 60.0}
    assert main(args) == 2                                # exists: refused, untouched
