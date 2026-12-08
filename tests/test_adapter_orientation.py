"""ADR-032: an upside-down page is digitized again turned 180 degrees (no digitizer needed)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from ecgqg.core.adapter import DigitizerAdapter


def _adapter(flips: list[bool]) -> tuple[DigitizerAdapter, list[tuple[np.ndarray, bool]]]:
    """An adapter whose digitizer reports `flips[i]` as layout_is_flipped on pass i."""
    a = object.__new__(DigitizerAdapter)
    a.wrapper = SimpleNamespace(identifier=SimpleNamespace(possibly_flipped=True))
    a.last_info = {"orientation_deg": 0, "passes": 0}
    calls: list[tuple[np.ndarray, bool]] = []

    def forward(rgb: np.ndarray) -> dict:
        calls.append((rgb.copy(), a.wrapper.identifier.possibly_flipped))
        return {"signal": {"layout_is_flipped": str(flips[len(calls) - 1])}, "pass": len(calls)}

    a._forward = forward  # type: ignore[method-assign]
    return a, calls


RGB = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)


def test_an_upright_page_takes_one_pass() -> None:
    a, calls = _adapter([False])
    out = a._forward_upright(RGB)
    assert out["pass"] == 1 and a.last_info["orientation_deg"] == 0
    assert len(calls) == 1 and calls[0][1] is True              # flip candidates are considered


def test_an_upside_down_page_is_turned_and_digitized_again() -> None:
    a, calls = _adapter([True, False])
    out = a._forward_upright(RGB)
    assert out["pass"] == 2 and a.last_info["orientation_deg"] == 180
    assert np.array_equal(calls[1][0], RGB[::-1, ::-1])         # the second pass sees the page turned


def test_a_page_flipped_both_ways_falls_back_to_upright_matching() -> None:
    a, calls = _adapter([True, True, False])
    out = a._forward_upright(RGB)
    assert out["pass"] == 3 and a.last_info["orientation_deg"] == 0
    assert np.array_equal(calls[2][0], RGB) and calls[2][1] is False  # as before ADR-032
    assert a.wrapper.identifier.possibly_flipped is True               # restored for the next image


def test_out_of_memory_is_retried_from_a_clean_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """ADR-038: an OOM is retried (cache released, wait); other errors and a lasting OOM are not hidden."""
    import torch

    from ecgqg.core import adapter as A

    monkeypatch.setattr(A, "OOM_RETRY_WAITS_S", (0.0, 0.0, 0.0))
    ad = A.DigitizerAdapter.__new__(A.DigitizerAdapter)
    ad._torch, ad.device = torch, "cpu"
    calls = {"n": 0}

    def flaky(n_oom: int, exc: type[BaseException] = torch.OutOfMemoryError,  # type: ignore[no-untyped-def]
              msg: str = "CUDA out of memory. Tried to allocate 2.09 GiB"):
        def f(rgb):  # type: ignore[no-untyped-def]
            calls["n"] += 1
            ad.last_info["passes"] += 1
            if calls["n"] <= n_oom:
                raise exc(msg)
            return {"ok": True}
        return f

    ad._forward_upright = flaky(2)
    assert ad._forward_retrying_oom(None) == {"ok": True}
    assert calls["n"] == 3 and ad.last_info == {"orientation_deg": 0, "passes": 1, "oom_retries": 2}
    calls["n"] = 0
    ad._forward_upright = flaky(9)
    with pytest.raises(torch.OutOfMemoryError):
        ad._forward_retrying_oom(None)
    assert calls["n"] == 4                                  # 1 + 3 retries, then the failure stands
    calls["n"] = 0
    ad._forward_upright = flaky(1, ValueError, "lead box outside the page")
    with pytest.raises(ValueError):
        ad._forward_retrying_oom(None)
    assert calls["n"] == 1                                  # not an OOM: no retry
    assert A.is_out_of_memory("AcceleratorError: CUDA error: out of memory") and not A.is_out_of_memory("NO_GRID")
