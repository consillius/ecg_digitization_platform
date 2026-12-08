"""ADR-032: an upside-down page is digitized again turned 180 degrees (no digitizer needed)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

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
