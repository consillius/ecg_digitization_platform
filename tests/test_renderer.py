"""A3 Overlay renderer: correct channels, exact geometry and byte-identical output.

Golden files: tests/golden/renders.json holds the sha256 of every rendered tensor for the
hand-built fixture and for the cached digitizer results in tests/golden/pages/. Set
ECGQG_UPDATE_GOLDEN=1 to regenerate them after an intentional renderer change (which must
also bump RENDERER_VERSION).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
from checks import grid_alignment, trace_on_ink
from fixtures import make_result

from ecgqg.contracts import ContractError, load_digitizer_result
from ecgqg.core.renderer import RENDERER_VERSION, RenderSpec, crop_box_for, render, render_all

GOLDEN = Path(__file__).parent / "golden"
GOLDEN_FILE = GOLDEN / "renders.json"
UPDATE = os.environ.get("ECGQG_UPDATE_GOLDEN") == "1"


def _sha(li) -> str:
    return hashlib.sha256(li.tensor.tobytes()).hexdigest()


def test_shapes_and_metadata(fixture_result):
    res, _ = fixture_result
    li = render(res, "V2")
    assert li.tensor.shape == (6, 384, 768) and li.tensor.dtype == np.uint8
    assert li.renderer_version == RENDERER_VERSION and li.has_trace_prob
    x0, y0, x1, y1 = res.region("V2").box
    bw, bh = x1 - x0, y1 - y0
    cx0, cy0, cx1, cy1 = li.crop_box
    assert cx0 == np.floor(x0 - 0.02 * bw) and cx1 == np.ceil(x1 + 0.02 * bw)
    assert cy0 == np.floor(y0 - 0.5 * bh) and cy1 == np.ceil(y1 + 0.5 * bh)
    assert li.scale == pytest.approx((768 / (cx1 - cx0), 384 / (cy1 - cy0)))


def test_trace_channel_sits_on_ink(fixture_result):
    res, _ = fixture_result
    for li in render_all(res):
        assert trace_on_ink(li) > 0.97, li.region_id


def test_trace_channel_detects_a_wrong_claim(fixture_result):
    """If the digitizer's signal is wrong, channel 3 leaves the ink."""
    res, _ = fixture_result
    sig = {k: v.copy() for k, v in res.signals.items()}
    sig["V2"] = sig["V2"] * 1.6 + 0.3                       # gain and offset error
    bad = res.model_copy(update={"signals": sig})
    assert trace_on_ink(render(bad, "V2")) < 0.6


def test_trace_is_drawn_only_inside_region_window(fixture_result):
    res, _ = fixture_result
    li = render(res, "II-rhythm#1")
    cols = np.flatnonzero(li.tensor[3].max(axis=0) > 0)
    r = res.region("II-rhythm#1")
    x_lo = (r.x_at_t0 - li.crop_box[0]) * li.scale[0]
    x_hi = (r.x_at_t0 + 2.5 * 25 * 8 - li.crop_box[0]) * li.scale[0]
    assert cols.min() >= x_lo - 3 and cols.max() <= x_hi + 3


def test_trace_line_width_is_two_pixels(fixture_result):
    res, _ = fixture_result
    t = render(res, "V1").tensor[3]
    flat = t[:, 50:700]
    widths = (flat >= 128).sum(axis=0)
    # on flat stretches the anti-aliased 2 px line covers about 2 rows at >= 50 %
    assert 1 <= np.median(widths[widths > 0]) <= 3


def test_grid_channel_aligns_with_printed_grid(fixture_result):
    res, _ = fixture_result
    for li in render_all(res):
        minor, major = grid_alignment(li)
        assert minor > 1.5 and major > 1.05, (li.region_id, minor, major)
        assert set(np.unique(li.tensor[4])) <= {0, 96, 255}


def test_grid_channel_detects_wrong_scale(fixture_result):
    res, _ = fixture_result
    wrong = res.model_copy(update={"px_per_mm": (8.0 * 1.07, 8.0 * 1.07)})
    minor_ok, _ = grid_alignment(render(res, "V5"))
    minor_bad, _ = grid_alignment(render(wrong, "V5"))
    assert minor_bad < minor_ok * 0.7


def test_trace_prob_channel_and_absence():
    res, _ = make_result(1, with_prob=False)
    li = render(res, "aVL")
    assert not li.has_trace_prob and not li.tensor[5].any()
    res2, _ = make_result(1, with_prob=True)
    li2 = render(res2, "aVL")
    assert li2.tensor[5].max() > 200
    # probability mass lies on the redrawn trace
    on = li2.tensor[5][li2.tensor[3] >= 128].mean()
    off = li2.tensor[5][li2.tensor[3] == 0].mean()
    assert on > 10 * off


def test_padding_outside_the_image_is_white_and_recorded(fixture_result):
    res, _ = fixture_result
    regs = list(res.regions)
    i = next(i for i, r in enumerate(regs) if r.region_id == "I")
    regs[i] = regs[i].model_copy(update={"box": (0, 0, regs[i].box[2], 200)})   # top-left corner
    edge = res.model_copy(update={"regions": regs})
    li = render(edge, "I")
    assert li.crop_box[0] < 0 and li.crop_box[1] < 0
    assert 0.2 < li.pad_fraction < 0.5
    assert (li.tensor[:3, :5, :5] == 255).all()       # white padding
    assert render(res, "V3").pad_fraction == 0.0


def test_deterministic_and_spec_respected(fixture_result):
    res, _ = fixture_result
    a, b = render(res, "aVF"), render(res, "aVF")
    assert np.array_equal(a.tensor, b.tensor)
    with pytest.raises(ContractError):        # the 4.2 contract fixes 6 x 384 x 768 at schema 1.0
        render(res, "aVF", RenderSpec(out_h=320, out_w=640))
    assert crop_box_for((100, 100, 200, 140)) == (98, 80, 202, 160)


def _golden_renders() -> dict[str, str]:
    out = {}
    for seed in (0, 1):
        res, _ = make_result(seed)
        for li in render_all(res):
            out[f"fixture{seed}/{li.region_id}"] = _sha(li)
    for page in sorted((GOLDEN / "pages").glob("*")) if (GOLDEN / "pages").exists() else []:
        res = load_digitizer_result(page)
        for li in render_all(res):
            out[f"{page.name}/{li.region_id}"] = _sha(li)
    return out


def test_golden_files():
    got = _golden_renders()
    if UPDATE or not GOLDEN_FILE.exists():
        GOLDEN_FILE.write_text(json.dumps({"renderer_version": RENDERER_VERSION, "sha256": got}, indent=1))
        pytest.skip("golden renders written")
    golden = json.loads(GOLDEN_FILE.read_text())
    assert golden["renderer_version"] == RENDERER_VERSION
    assert got.keys() == golden["sha256"].keys()
    diff = [k for k in got if got[k] != golden["sha256"][k]]
    assert not diff, f"{len(diff)} renders changed, e.g. {diff[:3]}"
