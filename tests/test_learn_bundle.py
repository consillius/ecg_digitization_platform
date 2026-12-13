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
from ecgqg.learn.data import EvalDataset, ShardSplit
from ecgqg.learn.model import Inspector

FIXTURE_COMMIT = "0" * 40          # the digitizer commit the fixture cache records


@pytest.fixture(autouse=True)
def _fixture_digitizer(monkeypatch) -> None:
    """The fixture's pages come from a stand-in digitizer; the bundle is checked against it."""
    from ecgqg.core import adapter

    monkeypatch.setattr(adapter, "DIGITIZER_COMMIT", FIXTURE_COMMIT)


@pytest.fixture(scope="module")
def chain(tiny_chain) -> dict[str, object]:
    return tiny_chain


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
    assert set(b.manifest.files) == {"model/member_0.safetensors", "model/member_1.safetensors", "calibration.json",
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


@pytest.mark.parametrize("target", ["calibration.json", "runtime.yaml", "model/member_1.safetensors"])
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


# ------------------------------------------------------------------ release format (ADR-046)
def _reseal(out: Path) -> None:
    """Rehash a bundle's files after a test edits one, so only the edit itself is under test."""
    from ecgqg.contracts import load_manifest, save_manifest, sha256_file

    man = load_manifest(out / "manifest.json", verify_files=False)
    files = {f.relative_to(out).as_posix(): sha256_file(f) for f in sorted(out.rglob("*"))
             if f.is_file() and f.name != "manifest.json"}
    save_manifest(man.model_copy(update={"files": files}), out / "manifest.json")


def _edit_runtime(out: Path, edit) -> None:  # type: ignore[no-untyped-def]
    rt = yaml.safe_load((out / "runtime.yaml").read_text())
    edit(rt)
    (out / "runtime.yaml").write_text(yaml.safe_dump(rt, sort_keys=False))
    _reseal(out)


def test_members_are_tensors_only_and_runtime_yaml_rebuilds_them(chain, tmp_path: Path) -> None:
    out = _bundle(chain, tmp_path / "b")
    rt = yaml.safe_load((out / "runtime.yaml").read_text())
    sec = rt["model"]
    assert sec["format"] == "safetensors" and sec["ensemble"] == C4.ENSEMBLE_RULE
    for m in rt["members"]:
        raw = (out / m["file"]).read_bytes()
        n = int.from_bytes(raw[:8], "little")                 # safetensors: header length, JSON header, data
        header = json.loads(raw[8:8 + n])
        tensors = {k: v for k, v in header.items() if k != "__metadata__"}
        assert len(raw) == 8 + n + max(v["data_offsets"][1] for v in tensors.values())   # nothing else in it
        ck = torch.load(Path(m["source"]), map_location="cpu", weights_only=True)
        assert m["source_sha256"] == C4.sha256_file(Path(m["source"]))
        # the architecture and input come from runtime.yaml alone and equal the training config's
        cfg = C4.config_from_model_section(rt["model_id"], sec)
        trained = C4.ModelConfig.model_validate(ck["config"])
        assert cfg.input == trained.input and cfg.model == trained.model.model_copy(update={"pretrained": False})
        np.testing.assert_allclose(sec["normalization"]["mean"], ck["model"]["in_mean"].flatten().numpy(), rtol=1e-6)


@pytest.mark.parametrize("edit,match", [
    (lambda rt: rt["model"]["normalization"]["mean"].__setitem__(0, 0.0), "in_mean differs"),
    (lambda rt: rt["model"]["ensemble"].__setitem__("u", "median"), "ensemble rule"),
    (lambda rt: rt["model"]["architecture"].__setitem__("head_hidden", 7), "size mismatch"),
    (lambda rt: rt.pop("model"), "member format"),
])
def test_a_model_section_that_does_not_match_the_weights_is_refused(chain, tmp_path: Path, edit, match) -> None:
    out = _bundle(chain, tmp_path / "b")
    _edit_runtime(out, edit)
    if match == "size mismatch":                              # found when the weights are loaded into it
        b = C4.load_bundle(out)
        with pytest.raises(RuntimeError, match=match):
            Inspector(b.members[0]["config"], pretrained=False).load_state_dict(b.members[0]["state"])
        return
    with pytest.raises(C4.BundleError, match=match):
        C4.load_bundle(out)


def _schema_10_bundle(chain, out: Path) -> Path:
    """A bundle as C4 wrote it before ADR-046: the runs' model.pt copied as model/member_k.pt."""
    _bundle(chain, out)
    for f in (out / "model").iterdir():
        f.unlink()
    members = []
    for k, run in enumerate(chain["runs"]):
        shutil.copyfile(Path(run) / "model.pt", out / "model" / f"member_{k}.pt")
        members.append({"file": f"model/member_{k}.pt", "seed": k, "sha256": C4.sha256_file(Path(run) / "model.pt"),
                        "source": str(Path(run) / "model.pt")})

    def to_10(rt: dict) -> None:
        rt.pop("model")
        rt["schema_version"], rt["members"] = "1.0", members

    _edit_runtime(out, to_10)
    return out


def test_a_schema_10_bundle_is_refused_with_the_conversion_command(chain, tmp_path: Path) -> None:
    old = _schema_10_bundle(chain, tmp_path / "old")
    with pytest.raises(C4.BundleError, match="bundle-convert"):
        C4.load_bundle(old)


def test_conversion_keeps_the_weights_and_the_calibration_exactly(chain, tmp_path: Path) -> None:
    old = _schema_10_bundle(chain, tmp_path / "old")
    new = C4.convert_bundle(old, tmp_path / "new")
    b = C4.load_bundle(new)
    assert b.version == "new" and b.runtime["schema_version"] == C4.BUNDLE_SCHEMA
    for name in ("calibration.json", "calibration.report.json"):
        assert (new / name).read_bytes() == (old / name).read_bytes()
    old_rt = yaml.safe_load((old / "runtime.yaml").read_text())
    for m, o in zip(b.members, old_rt["members"], strict=True):
        orig = torch.load(old / o["file"], map_location="cpu", weights_only=True)["model"]
        assert m["state"].keys() == orig.keys() and all(torch.equal(m["state"][n], orig[n]) for n in orig)
    assert [m["source_sha256"] for m in b.runtime["members"]] == [o["sha256"] for o in old_rt["members"]]
    with pytest.raises(C4.BundleError, match="never overwritten"):
        C4.convert_bundle(old, new)
    with pytest.raises(C4.BundleError, match="only schema 1.0"):
        C4.convert_bundle(new, tmp_path / "again")


def test_cli_bundle_convert(chain, tmp_path: Path) -> None:
    from ecgqg.cli import main

    old = _schema_10_bundle(chain, tmp_path / "old")
    assert main(["bundle-convert", "--src", str(old), "--out", str(tmp_path / "v1.1"), "--version", "v1.1-cpu"]) == 0
    assert C4.load_bundle(tmp_path / "v1.1").version == "v1.1-cpu"
