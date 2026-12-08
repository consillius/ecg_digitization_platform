"""C1 trainer guarantees, on CPU with a tiny backbone (the same code that runs on MPS and CUDA)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from learn_helpers import tiny_config

from ecgqg.learn import train as T
from ecgqg.learn.data import ShardSplit
from ecgqg.learn.model import Inspector


def _status(out: Path) -> dict:
    return json.loads((out / "status.json").read_text())


def _epochs(out: Path) -> list[dict]:
    with open(out / "metrics_epochs.csv") as fh:
        return list(csv.DictReader(fh))


def _weights(path: Path) -> dict[str, torch.Tensor]:
    return torch.load(path, map_location="cpu", weights_only=True)["model"]


def test_end_to_end_run_directory(learn_shards: Path, tmp_path: Path) -> None:
    out = tmp_path / "run"
    cfg = tiny_config()
    assert T.Trainer(cfg, 0, out, learn_shards).run() == T.EXIT_OK
    st = _status(out)
    assert st["state"] == "finished" and st["reason"] == "max_epochs" and st["global_step"] == 8
    for f in ("config.yaml", "provenance.json", "checkpoints/last.pt", "checkpoints/best.pt", "model.pt",
              "metrics_steps.csv", "metrics_epochs.csv"):
        assert (out / f).exists(), f
    assert any((out / "tb").iterdir())
    saved = yaml.safe_load((out / "config.yaml").read_text())
    assert saved["seed"] == 0 and saved["model"]["name"] == "smoke" and saved["machine"]["name"] == "cpu"
    prov = json.loads((out / "provenance.json").read_text())
    assert prov["n_train"] == 32 and prov["device_class"] == "cpu" and prov["labels_sha256"]
    rows = _epochs(out)
    assert [int(r["epoch"]) for r in rows] == [0, 1] and all(np.isfinite(float(r["train_loss"])) for r in rows)
    # model.pt is self-describing: config + weights rebuild the inspector
    final = torch.load(out / "model.pt", map_location="cpu", weights_only=True)
    assert final["best_epoch"] == st["best_epoch"] and final["stop_reason"] == "max_epochs"
    assert final["val_metrics"]["spearman"] == pytest.approx(st["best_spearman"])
    m = Inspector(type(cfg.model).model_validate(final["config"]), pretrained=False)
    m.load_state_dict(final["model"])
    # a finished run is not redone
    mtime = (out / "model.pt").stat().st_mtime_ns
    assert T.Trainer(cfg, 0, out, learn_shards).run() == T.EXIT_OK
    assert (out / "model.pt").stat().st_mtime_ns == mtime


def test_a_crash_and_resume_gives_the_uninterrupted_result(learn_shards: Path, tmp_path: Path,
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill mid-epoch (after global step 5 of 8), resume: final weights identical, bit for bit."""
    cfg = tiny_config(machine={"checkpoint_every_min": 0})          # checkpoint after every step
    ref = tmp_path / "ref"
    assert T.Trainer(cfg, 0, ref, learn_shards).run() == T.EXIT_OK

    out = tmp_path / "crashed"
    real_loss, calls = T.inspector_loss, {"n": 0}

    def crashing_loss(*a, **k):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        if calls["n"] == 15:          # 8 train + 4 val calls in epoch 0, then step 5 = calls 13-14
            raise KeyboardInterrupt
        return real_loss(*a, **k)

    monkeypatch.setattr(T, "inspector_loss", crashing_loss)
    with pytest.raises(KeyboardInterrupt):
        T.Trainer(cfg, 0, out, learn_shards).run()
    ck = torch.load(out / "checkpoints" / "last.pt", map_location="cpu", weights_only=True)
    assert ck["state"]["global_step"] == 5 and ck["state"]["epoch"] == 1 and ck["state"]["step_in_epoch"] == 1
    monkeypatch.setattr(T, "inspector_loss", real_loss)
    assert T.Trainer(cfg, 0, out, learn_shards).run() == T.EXIT_OK
    a, b = _weights(ref / "model.pt"), _weights(out / "model.pt")
    assert all(torch.equal(a[k], b[k]) for k in a)
    la, lb = _weights(ref / "checkpoints" / "last.pt"), _weights(out / "checkpoints" / "last.pt")
    assert all(torch.equal(la[k], lb[k]) for k in la)
    ea, eb = _epochs(ref), _epochs(out)
    assert [r["val_spearman"] for r in ea] == [r["val_spearman"] for r in eb]
    assert [r["train_loss"] for r in ea] == [r["train_loss"] for r in eb]


def test_a_different_machine_config_gives_the_same_weights(learn_shards: Path, tmp_path: Path) -> None:
    """Micro-batch and worker count are speed settings: same seed, same data stream, same model."""
    a, b = tmp_path / "a", tmp_path / "b"
    assert T.Trainer(tiny_config(machine={"micro_batch": 8}), 0, a, learn_shards).run() == 0
    assert T.Trainer(tiny_config(machine={"micro_batch": 4, "loader_workers": 2}), 0, b, learn_shards).run() == 0
    wa, wb = _weights(a / "model.pt"), _weights(b / "model.pt")
    # accumulation changes float summation order, so equal up to rounding, not bit for bit
    assert all(torch.allclose(wa[k], wb[k], rtol=1e-4, atol=1e-5) for k in wa)


def test_a_non_finite_loss_stops_and_keeps_the_last_good_checkpoint(learn_shards: Path, tmp_path: Path,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = tiny_config(machine={"checkpoint_every_min": 0})
    real_loss, calls = T.inspector_loss, {"n": 0}

    def nan_loss(*a, **k):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        loss, ls, lm = real_loss(*a, **k)
        return (loss * float("nan"), ls, lm) if calls["n"] == 7 else (loss, ls, lm)   # step 4

    monkeypatch.setattr(T, "inspector_loss", nan_loss)
    out = tmp_path / "run"
    assert T.Trainer(cfg, 0, out, learn_shards).run() == T.EXIT_NONFINITE
    st = _status(out)
    assert st["state"] == "stopped_nonfinite" and "global step 3" in st["message"]
    ck = torch.load(out / "checkpoints" / "last.pt", map_location="cpu", weights_only=True)
    assert ck["state"]["global_step"] == 3
    assert all(torch.isfinite(v).all() for v in ck["model"].values() if v.is_floating_point())
    assert not (out / "model.pt").exists()


def test_a_non_finite_gradient_also_stops(learn_shards: Path, tmp_path: Path,
                                          monkeypatch: pytest.MonkeyPatch) -> None:
    real = torch.nn.utils.clip_grad_norm_
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", lambda *a, **k: real(*a, **k) * float("inf"))
    out = tmp_path / "run"
    assert T.Trainer(tiny_config(), 0, out, learn_shards).run() == T.EXIT_NONFINITE
    assert "gradient norm" in _status(out)["message"]


def test_resume_refuses_a_different_model_config_or_seed(learn_shards: Path, tmp_path: Path) -> None:
    out = tmp_path / "run"
    cfg = tiny_config(model={"schedule": {"max_epochs": 1}})
    assert T.Trainer(cfg, 0, out, learn_shards).run() == T.EXIT_OK
    other = tiny_config(model={"schedule": {"max_epochs": 1}, "optim": {"lr_heads": 5e-4}})
    assert T.Trainer(other, 0, out, learn_shards).run() == T.EXIT_REFUSED
    assert T.Trainer(cfg, 1, out, learn_shards).run() == T.EXIT_REFUSED
    faster = tiny_config(model={"schedule": {"max_epochs": 1}}, machine={"eval_batch": 4})
    assert T.Trainer(faster, 0, out, learn_shards).run() == T.EXIT_OK        # machine change is fine


def test_the_time_limit_validates_and_keeps_the_best(learn_shards: Path, tmp_path: Path) -> None:
    out = tmp_path / "run"
    cfg = tiny_config(model={"schedule": {"max_hours": 1e-9}})
    assert T.Trainer(cfg, 0, out, learn_shards).run() == T.EXIT_OK
    st = _status(out)
    assert st["reason"] == "time_limit" and st["global_step"] == 1 and st["best_epoch"] == 0
    assert (out / "model.pt").exists() and len(_epochs(out)) == 1


def test_early_stopping_after_patience_epochs_without_gain(learn_shards: Path, tmp_path: Path,
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    rhos = iter([0.5, 0.6, 0.55, 0.58, 0.9, 0.9])
    real = T.Trainer.validate

    def fake_validate(self):  # type: ignore[no-untyped-def]
        out = real(self)
        out["spearman"] = next(rhos)
        return out

    monkeypatch.setattr(T.Trainer, "validate", fake_validate)
    out = tmp_path / "run"
    cfg = tiny_config(model={"schedule": {"max_epochs": 6, "patience": 2}})
    assert T.Trainer(cfg, 0, out, learn_shards).run() == T.EXIT_OK
    st = _status(out)
    assert st["reason"] == "early_stopped" and st["best_epoch"] == 1 and st["epoch"] == 4
    assert torch.load(out / "model.pt", map_location="cpu", weights_only=True)["best_epoch"] == 1
    assert [r["best"] for r in _epochs(out)] == ["True", "True", "False", "False"]


def test_cli_train(learn_shards: Path, tmp_path: Path) -> None:
    from ecgqg.cli import main

    cfg = tiny_config(model={"schedule": {"max_epochs": 1}})
    (tmp_path / "model.yaml").write_text(yaml.safe_dump(cfg.model.model_dump(mode="json")))
    (tmp_path / "cpu.yaml").write_text(yaml.safe_dump(cfg.machine.model_dump(mode="json")))
    out = tmp_path / "run"
    assert main(["train", "--config", str(tmp_path / "model.yaml"), "--machine", str(tmp_path / "cpu.yaml"),
                 "--seed", "2", "--out", str(out), "--shards", str(learn_shards)]) == 0
    assert _status(out)["state"] == "finished" and yaml.safe_load((out / "config.yaml").read_text())["seed"] == 2


def test_overfit_mode_trains_and_validates_on_the_same_fixed_regions(learn_shards: Path, tmp_path: Path) -> None:
    cfg = tiny_config(model={"schedule": {"overfit_regions": 8, "max_epochs": 2}})
    tr = T.Trainer(cfg, 0, tmp_path / "fit", learn_shards)
    tr._load_data()
    assert tr.train_split.n == 8 and tr.val_split is tr.train_split
    again = T.Trainer(cfg, 0, tmp_path / "fit2", learn_shards)
    again._load_data()
    assert again.train_split.region_id == tr.train_split.region_id          # fixed by the seed
    pick = np.sort(np.random.default_rng([0, 0x0F17]).permutation(32)[:8])
    full = ShardSplit(learn_shards, "train")
    assert np.array_equal(tr.train_split.read(3), full.read(int(pick[3])))     # a view of the same bytes
    assert tr.train_split.log_error[3] == full.log_error[pick[3]]
    assert T.Trainer(cfg, 0, tmp_path / "run", learn_shards).run() == T.EXIT_OK
    assert json.loads((tmp_path / "run" / "provenance.json").read_text())["n_val"] == 8
    with pytest.raises(ValueError, match="overfit_regions"):
        T.Trainer(tiny_config(model={"schedule": {"overfit_regions": 999}}), 0, tmp_path / "x", learn_shards).run()


def test_a_requested_stop_checkpoints_the_step_and_resumes_exactly(learn_shards: Path, tmp_path: Path,
                                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    """SIGTERM mid-epoch (a session deadline): the step finishes, last.pt is written, exit 5;
    the same command resumes and ends bit for bit where an uninterrupted run ends."""
    import os
    import signal

    cfg = tiny_config()                                   # checkpoint_every_min 30: no periodic save here
    ref = tmp_path / "ref"
    assert T.Trainer(cfg, 0, ref, learn_shards).run() == T.EXIT_OK

    out = tmp_path / "stopped"
    real_loss, calls = T.inspector_loss, {"n": 0}

    def loss_then_sigterm(*a, **k):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        if calls["n"] == 13:          # first micro-batch of global step 5 (8 train + 4 val calls before)
            os.kill(os.getpid(), signal.SIGTERM)
        return real_loss(*a, **k)

    monkeypatch.setattr(T, "inspector_loss", loss_then_sigterm)
    assert T.Trainer(cfg, 0, out, learn_shards).run() == T.EXIT_STOPPED
    assert _status(out)["state"] == "stopped"
    ck = torch.load(out / "checkpoints" / "last.pt", map_location="cpu", weights_only=True)
    assert ck["state"]["global_step"] == 5 and ck["state"]["epoch"] == 1 and ck["state"]["step_in_epoch"] == 1
    assert signal.getsignal(signal.SIGTERM) is not None and calls["n"] == 14      # the step was completed
    monkeypatch.setattr(T, "inspector_loss", real_loss)
    assert T.Trainer(cfg, 0, out, learn_shards).run() == T.EXIT_OK
    a, b = _weights(ref / "model.pt"), _weights(out / "model.pt")
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert [r["train_loss"] for r in _epochs(ref)] == [r["train_loss"] for r in _epochs(out)]
