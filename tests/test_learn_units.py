"""C1 building blocks: configs, model, loss, sampler, augmentation, metrics, LR schedule."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from learn_helpers import tiny_config
from scipy.stats import spearmanr
from torch.utils.data import DataLoader

from ecgqg.contracts import ContractError
from ecgqg.contracts.tables import LABEL_FLOOR_MV
from ecgqg.learn.config import ROOT, AugmentSection, InputSection, SamplingSection, load_train_config
from ecgqg.learn.data import EpochSampler, ShardSplit, TrainDataset, augment, model_input, translate
from ecgqg.learn.metrics import auroc, localisation_hit_rate, validation_metrics
from ecgqg.learn.model import Inspector, inspector_loss, param_groups, widen_first_conv
from ecgqg.learn.train import lr_lambda

MODELS = ["model", "model_mac", "ablation_image_only", "ablation_no_grid", "smoke"]
MACHINES = ["cuda", "cuda_12gb", "spark", "mps", "cpu"]


# ------------------------------------------------------------------ configs
@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("machine", MACHINES)
def test_every_shipped_config_pair_is_valid(model: str, machine: str) -> None:
    cfg = load_train_config(ROOT / "configs" / f"{model}.yaml", ROOT / "configs" / "machine" / f"{machine}.yaml")
    assert cfg.micro_batch * cfg.accum_steps == cfg.model.optim.batch


def test_design_defaults_and_mac_plan() -> None:
    d = load_train_config(ROOT / "configs/model.yaml", ROOT / "configs/machine/cpu.yaml").model
    assert d.model.backbone == "convnext_tiny.fb_in22k_ft_in1k" and d.input.size == (384, 768)
    assert d.optim.batch == 64 and d.loss.huber_delta == 0.5 and d.sampling.hard_share == 0.30
    mac = load_train_config(ROOT / "configs/model_mac.yaml", ROOT / "configs/machine/mps.yaml").model
    assert mac.input.size == (320, 640) and mac.schedule.epoch_regions == 60000
    assert mac.model == d.model and mac.optim == d.optim and mac.augment == d.augment   # inherited


def test_unknown_or_misplaced_keys_are_refused(tmp_path: Path) -> None:
    (tmp_path / "m.yaml").write_text("base: %s\noptim: {micro_batch: 8}\n" % (ROOT / "configs/model.yaml"))
    with pytest.raises(ContractError, match="micro_batch"):           # a machine setting in a model file
        load_train_config(tmp_path / "m.yaml", ROOT / "configs/machine/cpu.yaml")
    (tmp_path / "c.yaml").write_text("base: %s\nlr_backbone: 0.1\n" % (ROOT / "configs/machine/cpu.yaml"))
    with pytest.raises(ContractError, match="lr_backbone"):           # a model setting in a machine file
        load_train_config(ROOT / "configs/model.yaml", tmp_path / "c.yaml")


def test_micro_batch_is_a_ceiling_and_must_divide_the_batch() -> None:
    assert tiny_config(machine={"micro_batch": 64}).accum_steps == 1     # batch 8 fits in one step
    assert tiny_config(machine={"micro_batch": 2}).accum_steps == 4
    with pytest.raises(ValueError, match="multiple"):
        tiny_config(machine={"micro_batch": 3})


def test_only_the_device_module_names_a_device() -> None:
    """Platform independence: no learning module except device.py branches on a device type."""
    src = ROOT / "src" / "ecgqg" / "learn"
    for f in src.glob("*.py"):
        if f.name in ("device.py", "config.py"):
            continue
        text = f.read_text()
        assert not re.search(r"""["'](cuda|mps)["']|\.cuda\(|torch\.(cuda|mps|backends)\.""", text), f.name


# ------------------------------------------------------------------ model
def test_widened_stem_copies_rgb_and_averages_for_the_rest() -> None:
    conv = torch.nn.Conv2d(3, 8, 4, 4)
    net = torch.nn.Sequential(conv, torch.nn.ReLU())
    w = conv.weight.detach().clone()
    new = widen_first_conv(net, [0, 1, 2, 3, 4, 5])
    assert net[0] is new and new.in_channels == 6
    assert torch.equal(new.weight[:, :3], w)
    for c in (3, 4, 5):
        assert torch.allclose(new.weight[:, c], w.mean(1))


def test_empty_overlays_leave_the_pretrained_function_unchanged() -> None:
    """With channels 3-5 at zero, the widened model computes exactly what the 3-channel one does."""
    torch.manual_seed(0)
    c6 = tiny_config().model
    c3 = tiny_config(model={"input": {"channels": [0, 1, 2]}}).model
    m6, m3 = Inspector(c6).eval(), Inspector(c3).eval()
    sd = {k: v for k, v in m6.state_dict().items() if not k.startswith("in_")}
    stem = next(k for k, v in sd.items() if v.ndim == 4 and v.shape[1] == 6)
    sd[stem] = sd[stem][:, :3]
    m3.load_state_dict(sd, strict=False)
    rgb = torch.randint(0, 256, (2, 3, 64, 128)).float()
    x6 = torch.cat([rgb, torch.zeros(2, 3, 64, 128)], 1)
    with torch.no_grad():
        a, b = m6(x6), m3(rgb)
    assert torch.allclose(a[0], b[0], atol=1e-5) and torch.allclose(a[1], b[1], atol=1e-5)


@pytest.mark.parametrize(("size", "native"), [((384, 768), 24), ((320, 640), 20), ((64, 128), 4)])
def test_output_shapes_at_every_input_size(size: tuple[int, int], native: int) -> None:
    cfg = tiny_config(model={"input": {"size": list(size)}}).model
    m = Inspector(cfg).eval()
    with torch.no_grad():
        f = m.backbone.forward_features(torch.zeros(1, 6, *size))
        s, mp = m(torch.zeros(2, 6, *size))
    assert f.shape[-1] == native and s.shape == (2,) and mp.shape == (2, 24)


def test_resnet34_fallback_builds() -> None:
    m = Inspector(tiny_config(model={"model": {"backbone": "resnet34"}}).model).eval()
    with torch.no_grad():
        s, mp = m(torch.zeros(1, 6, 64, 128))
    assert m.backbone.conv1.in_channels == 6 and s.shape == (1,) and mp.shape == (1, 24)


def test_loss_is_huber_scalar_plus_half_mean_map_huber() -> None:
    cfg = tiny_config().model.loss
    s, y = torch.tensor([1.0, 0.2]), torch.tensor([0.0, 0.0])
    mp, ym = torch.zeros(2, 24), torch.zeros(2, 24)
    mp[0, 0] = 2.0
    loss, ls, lm = inspector_loss(s, mp, y, ym, cfg)
    want_s = (0.5 * (1.0 - 0.25) + 0.5 * 0.2 ** 2) / 2            # Huber(delta 0.5)
    want_m = 0.5 * (2.0 - 0.25) / 48
    assert ls.item() == pytest.approx(want_s) and lm.item() == pytest.approx(want_m)
    assert loss.item() == pytest.approx(want_s + 0.5 * want_m)


def test_param_groups_cover_every_parameter_once() -> None:
    m = Inspector(tiny_config().model)
    groups = param_groups(m, 2e-4, 1e-3, 0.05, decay_norm_and_bias=False)
    ids = [id(p) for g in groups for p in g["params"]]
    assert sorted(ids) == sorted(id(p) for p in m.parameters()) and len(ids) == len(set(ids))
    by = {g["name"]: g for g in groups}
    assert by["heads"]["lr"] == 1e-3 and by["backbone"]["lr"] == 2e-4
    assert by["backbone_nodecay"]["weight_decay"] == 0.0 and by["backbone"]["weight_decay"] == 0.05
    assert all(p.ndim == 1 for p in by["backbone_nodecay"]["params"])
    assert {g["name"] for g in param_groups(m, 1, 1, 0.05, True)} == {"backbone", "heads"}


def test_lr_schedule_warms_up_then_decays_to_the_floor() -> None:
    f = lr_lambda(10, 110, 0.01)
    assert f(0) == pytest.approx(0.1) and f(9) == pytest.approx(1.0)
    assert f(60) == pytest.approx(0.01 + 0.99 * 0.5)
    assert f(110) == pytest.approx(0.01) and f(500) == pytest.approx(0.01)


# ------------------------------------------------------------------ data
def test_model_input_selects_then_resizes() -> None:
    t = np.zeros((6, 384, 768), np.uint8)
    t[4] = 200
    x = model_input(t, InputSection(channels=[0, 4], size=(320, 640)))
    assert x.shape == (2, 320, 640) and (x[1] == 200).all()
    assert model_input(t, InputSection()).shape == (6, 384, 768)


def test_translation_moves_all_channels_and_fills_with_paper_and_nothing() -> None:
    x = np.zeros((6, 4, 5), np.uint8)
    x[:, 1, 1] = 7
    y = translate(x, 2, -1)
    assert (y[:, 3, 0] == 7).all() and (y == 7).sum() == 6
    assert (y[:3, 0] == 255).all() and (y[3:, 0] == 0).all()           # vacated rows
    assert (y[:3, :, 4] == 255).all() and (y[3:, :, 4] == 0).all()     # vacated column


def test_augmentation_is_reproducible_and_never_touches_overlay_values() -> None:
    rng = np.random.default_rng(1)
    x = rng.integers(0, 256, (6, 32, 64), dtype=np.uint8)
    cfg = AugmentSection(translate_px=0, blur_p=1.0, jpeg_p=1.0)
    a = augment(x, np.random.default_rng([3, 4, 5]), cfg)
    b = augment(x, np.random.default_rng([3, 4, 5]), cfg)
    assert np.array_equal(a, b)
    assert np.array_equal(a[3:], x[3:]) and not np.array_equal(a[:3], x[:3])


@pytest.mark.parametrize(("natural", "expect"), [(0.10, 0.30), (0.50, 0.50)])
def test_sampler_hard_share(natural: float, expect: float) -> None:
    n = 1000
    err = np.where(np.arange(n) < natural * n, 0.5, 0.01)
    s = EpochSampler(err, SamplingSection(), 20000, seed=0)
    got = (err[s.indices(0)] > 0.1).mean()
    assert abs(got - expect) < 0.015 and s.natural_hard_share == pytest.approx(natural)


def test_sampler_order_is_a_function_of_seed_and_epoch_and_resumes_mid_epoch() -> None:
    err = np.linspace(0, 0.3, 100)
    s = EpochSampler(err, SamplingSection(), 64, seed=3)
    full = list(s)
    assert full == list(EpochSampler(err, SamplingSection(), 64, seed=3))
    s.set_epoch(1)
    assert [k[2] for k in s] != [k[2] for k in full]
    s.set_epoch(0, start=40)
    assert list(s) == full[40:] and len(s) == 24


def test_manifest_split_must_match(learn_shards: Path) -> None:
    import shutil

    shutil.copytree(learn_shards / "val", learn_shards.parent / "x" / "train")
    with pytest.raises(ValueError, match="not 'test'"):
        (learn_shards.parent / "x" / "train").rename(learn_shards.parent / "x" / "test")
        ShardSplit(learn_shards.parent / "x", "test")


def test_the_data_stream_does_not_depend_on_the_number_of_workers(learn_shards: Path) -> None:
    cfg = tiny_config().model
    split = ShardSplit(learn_shards, "train")
    ds = TrainDataset(split, cfg.input, cfg.augment, seed=0)

    def stream(workers: int, context: str | None = None) -> list[torch.Tensor]:
        s = EpochSampler(split.error_mv, cfg.sampling, 24, seed=0)
        dl = DataLoader(ds, batch_size=4, sampler=s, num_workers=workers,
                        **({"multiprocessing_context": context} if workers else {}))
        return [x for x, _, _ in dl]

    a = stream(0)                       # opens the shard files in this process first
    # fork is Linux's default (workers inherit the open files); it is not fork-safe on macOS
    for ctx in ("spawn", "fork") if sys.platform.startswith("linux") else ("spawn",):
        b = stream(2, ctx)
        assert len(a) == 6 and all(torch.equal(u, v) for u, v in zip(a, b, strict=True)), ctx


# ------------------------------------------------------------------ metrics
def test_auroc_matches_the_pairwise_definition_with_ties() -> None:
    rng = np.random.default_rng(0)
    s = rng.integers(0, 5, 200).astype(float)
    pos = rng.random(200) < 0.3
    pairs = (s[pos][:, None] > s[~pos][None]).mean() + 0.5 * (s[pos][:, None] == s[~pos][None]).mean()
    assert auroc(s, pos) == pytest.approx(pairs)
    assert np.isnan(auroc(s, np.zeros(200, bool)))


def test_validation_metrics() -> None:
    rng = np.random.default_rng(0)
    y = rng.normal(-3, 1, 300).astype(np.float32)
    pred = y + rng.normal(0, 0.5, 300)
    ym = np.tile(y[:, None], (1, 24))
    out = validation_metrics(pred, ym, y, ym, [0.05, 0.1], 0.1)
    assert out["spearman"] == pytest.approx(spearmanr(pred, y).statistic)
    assert out["n"] == 300 and 0.5 < out["auroc@0.1"] <= 1.0 and out["map_mae_log"] == 0
    assert out["hit@0.1"] == 1.0                     # every slice of a bad region is bad here


def test_localisation_hit_rate_counts_the_argmax_slice() -> None:
    true = np.full((2, 24), np.log(0.0 + LABEL_FLOOR_MV))
    true[:, 5] = np.log(0.5 + LABEL_FLOOR_MV)
    pred = np.zeros((2, 24))
    pred[0, 5], pred[1, 9] = 1, 1
    assert localisation_hit_rate(pred, true, np.array([0.5, 0.5]), 0.1) == 0.5
