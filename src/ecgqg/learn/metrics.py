"""Validation metrics of section 6.10, on numpy arrays (no device code).

  spearman      rank correlation of the predicted and the true log-error (model selection)
  auroc@tau     the predicted log-error as a detector of e > tau (Mann-Whitney, ties averaged)
  hit@tau       among regions with e > tau, the share whose highest predicted map slice is a
                slice whose true error exceeds tau (localisation)
"""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import rankdata, spearmanr

from ecgqg.contracts.tables import LABEL_FLOOR_MV


def auroc(score: np.ndarray, positive: np.ndarray) -> float:
    pos = np.asarray(positive, bool)
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return math.nan
    r = rankdata(score)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def localisation_hit_rate(pred_map: np.ndarray, true_map_log: np.ndarray, error_mv: np.ndarray,
                          tau_mv: float) -> float:
    bad = error_mv > tau_mv
    if not bad.any():
        return math.nan
    top = pred_map[bad].argmax(axis=1)
    slice_err = np.exp(true_map_log[bad]) - LABEL_FLOOR_MV
    return float((slice_err[np.arange(len(top)), top] > tau_mv).mean())


def validation_metrics(pred: np.ndarray, pred_map: np.ndarray, y: np.ndarray, y_map: np.ndarray,
                       taus_mv: list[float], loc_tau_mv: float) -> dict[str, float]:
    error_mv = np.exp(y) - LABEL_FLOOR_MV
    rho = spearmanr(pred, y).statistic if len(y) > 2 and np.std(pred) > 0 else math.nan
    out = {"spearman": float(rho), "mae_log": float(np.mean(np.abs(pred - y))),
           "map_mae_log": float(np.mean(np.abs(pred_map - y_map))), "n": int(len(y))}
    for t in taus_mv:
        out[f"auroc@{t}"] = auroc(pred, error_mv > t)
        out[f"bad_share@{t}"] = float((error_mv > t).mean())
    out[f"hit@{loc_tau_mv}"] = localisation_hit_rate(pred_map, y_map, error_mv, loc_tau_mv)
    return out
