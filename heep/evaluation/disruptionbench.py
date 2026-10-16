"""DisruptionBench shot-classification metrics at the validation-selected threshold.

Ported from ``src/disruptionbench/metrics.py`` (``ModelEvaluator.classify_shot``,
``_first_alarm_index``, ``tpr_score``, ``fpr_score``, ``compute_AUC_Zhu``, ``auc``)
and ``src/disruptionbench/paper_metrics.py`` (``official_disruptionbench_metrics``,
the ``validation_calibrated`` part only) for the appendix table of the paper.

Conventions used by the paper (no repository-wide default exists): equal high
and low thresholds, one-sample hysteresis (``t_hysteresis = 0``, one crossing),
``t_useful = 40 ms``. A shot is predicted disruptive if its score reaches the
threshold at a sample whose remaining time is at least ``t_useful`` (normal
shots: anywhere). ``AUC_zhu`` sweeps 3001 fixed thresholds with a *strict*
``score > threshold`` rule over the whole trajectory and counts a disruptive shot
as a true positive when the remaining time at its first crossing is at least
``t_useful``. Scores are compared in float64.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
from sklearn.metrics import f1_score, precision_score, roc_auc_score

from heep.evaluation.deadlines import lead_time_tolerance
from heep.evaluation.protocol import DEADLINE_SECONDS


def _warning_times(item) -> np.ndarray:
    return np.asarray(item.get("warning_time_until_disrupt", item["time_until_disrupt"]), dtype=float).ravel()


def classify_shot(item, threshold, t_useful=DEADLINE_SECONDS):
    """Return ``(predicted, true, alarm_time, remaining_time_at_alarm)`` of one shot."""
    proba = np.asarray(item["proba_shot"], dtype=float).ravel()
    times = np.asarray(item["time_shot"], dtype=float).ravel()
    remaining = _warning_times(item)
    keep = remaining >= float(t_useful) - lead_time_tolerance(t_useful)
    proba, times, remaining = proba[keep], times[keep], remaining[keep]
    crossings = np.flatnonzero(proba >= float(threshold))
    if crossings.size:
        index = int(crossings[0])
        return 1, int(item["label_shot"]), float(times[index]), float(remaining[index])
    return 0, int(item["label_shot"]), math.nan, math.nan


def _trapezoid_auc(x, y):
    if x.shape[0] < 2:
        raise ValueError("at least 2 points are needed to compute area under curve")
    direction = 1
    dx = np.diff(x)
    if np.any(dx < 0):
        if np.all(dx <= 0):
            direction = -1
        else:
            raise ValueError("x is neither increasing nor decreasing")
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    return direction * trapezoid(y, x)


def zhu_thresholds() -> np.ndarray:
    """The 3001 thresholds of Zhu's AUC routine."""
    grid = np.column_stack([np.linspace(0, .1, 1001).reshape(-1, 1),
                            np.linspace(0.1, .9, 1001).reshape(-1, 1),
                            np.linspace(.9, 1, 1001).reshape(-1, 1)])
    return np.unique(grid)


def auc_zhu(unrolled, t_useful=DEADLINE_SECONDS):
    """Zhu's AUC: ``(auc, best_threshold, fpr_sorted, tpr_sorted)``."""
    thresholds = zhu_thresholds()
    labels = np.asarray([int(item["label_shot"]) for item in unrolled.values()])
    num_p = int(np.sum(labels == 1))
    num_n = int(np.sum(labels == 0))
    tolerance = lead_time_tolerance(t_useful)
    true_positive = np.zeros(thresholds.size, dtype=np.int64)
    false_positive = np.zeros(thresholds.size, dtype=np.int64)
    for label, item in zip(labels, unrolled.values()):
        proba = np.asarray(item["proba_shot"], dtype=float).ravel()
        if proba.size == 0:
            continue
        # First index with proba > t equals the first index whose running maximum exceeds t.
        running_max = np.maximum.accumulate(np.where(np.isnan(proba), -np.inf, proba))
        first = np.searchsorted(running_max, thresholds, side="right")
        alarmed = first < proba.size
        if label == 0:
            false_positive += alarmed
            continue
        remaining = _warning_times(item)
        at_alarm = remaining[np.minimum(first, proba.size - 1)]
        true_positive += alarmed & (at_alarm >= float(t_useful) - tolerance)
    with np.errstate(divide="ignore", invalid="ignore"):
        tpr = true_positive / num_p
        fpr = false_positive / num_n
    auc_score = _trapezoid_auc(fpr, tpr)
    order = np.argsort(fpr)
    fpr_s, tpr_s = fpr[order], tpr[order]
    best_idx = np.argsort(-fpr_s + tpr_s + 1)[-1]
    best_threshold = thresholds[np.argsort(fpr)][best_idx]
    return auc_score, best_threshold, fpr_s, tpr_s


def _safe(fn, *args, **kwargs):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return fn(*args, **kwargs)
    except Exception:  # the original evaluator skips metrics it cannot evaluate
        return math.nan


def disruptionbench_metrics(unrolled, threshold, t_useful=DEADLINE_SECONDS) -> dict:
    """TPR, FPR, F1, precision, ROC AUC of shot predictions, Zhu's AUC and mean warning time."""
    rows = [classify_shot(item, threshold, t_useful) for item in unrolled.values()]
    predicted = np.asarray([r[0] for r in rows])
    true = np.asarray([r[1] for r in rows])
    remaining = np.asarray([r[3] for r in rows], dtype=float)

    def tpr_score(y_true, y_pred):
        tp = np.sum((y_pred == 1) & (y_true == 1))
        fn = np.sum((y_pred == 0) & (y_true == 1))
        return tp / (tp + fn)

    def fpr_score(y_true, y_pred):
        fp = np.sum((y_pred == 1) & (y_true == 0))
        tn = np.sum((y_pred == 0) & (y_true == 0))
        return fp / (fp + tn)

    metrics = {
        "tpr": _safe(tpr_score, true, predicted),
        "fpr": _safe(fpr_score, true, predicted),
        "f1_score": _safe(f1_score, true, predicted),
        "precision_score": _safe(precision_score, true, predicted),
        "roc_auc_score": _safe(roc_auc_score, true, predicted),
    }
    zhu = _safe(auc_zhu, unrolled, t_useful)
    if isinstance(zhu, tuple):
        auc_score, best_threshold, fpr_s, tpr_s = zhu
        order = np.argsort(fpr_s)
        metrics.update({"AUC_zhu": float(auc_score), "best_thr_zhu": float(best_threshold),
                        "tpr_at_5%fpr_zhu": float(np.interp(0.05, fpr_s[order], tpr_s[order]))})
    else:
        metrics.update({"AUC_zhu": math.nan, "best_thr_zhu": math.nan, "tpr_at_5%fpr_zhu": math.nan})
    success = (true == 1) & (predicted == 1)
    warning_times = remaining[success]
    warning_times = warning_times[np.isfinite(warning_times)]
    return {
        "parameters": {"high_thr": float(threshold), "low_thr": float(threshold), "t_hysteresis": 0.0,
                       "t_useful": float(t_useful), "alarm_min_consecutive": 1},
        "metrics": {key: float(value) for key, value in metrics.items()},
        "awt_seconds": float(np.mean(warning_times)) if len(warning_times) else math.nan,
    }
