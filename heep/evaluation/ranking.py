"""Threshold-free deadline ranking metrics.

Ported from ``src/disruptionbench/shot_classification.py``
(``_max_alarm_threshold_score``, ``_safe_auc``, ``_safe_average_precision``,
``deadline_ranking_metrics``) and ``src/disruptionbench/paper_metrics.py``
(``deadline_shot_scores``, ``recall_at_normal_fpr``, ``partial_auroc``).

Deadline shot score ``v_i(w)``:

* disruptive shot: the largest (post-processed) score at a landmark that still
  meets the deadline, i.e. whose remaining time is ``>= w``;
* non-disruptive shot: the largest score over the whole trajectory;
* a disruptive shot without any eligible landmark (or an empty/non-finite
  trajectory) gets ``NO_ALARM_SCORE = -1``, below the valid score range. Such
  shots stay in the evaluation as positives that are never ranked above a
  normal shot with a valid score.

With ``min_consecutive > 1`` the score is the largest threshold that can emit an
alarm in the eligible range (maximum over windows of the window minimum).
Deadline AUROC is ``sklearn.metrics.roc_auc_score`` and Deadline AUPRC is
``sklearn.metrics.average_precision_score`` of these shot scores.
"""

from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import auc, average_precision_score, roc_auc_score, roc_curve

from heep.evaluation.alarms import causal_smooth, normalize_alarm_config
from heep.evaluation.deadlines import positive_valid_mask
from heep.evaluation.protocol import DEADLINE_SECONDS, NORMAL_FPR_TARGETS, PAUC_MAX_FPR

NO_ALARM_SCORE = -1.0


def max_alarm_threshold_score(scores, valid_alarm_mask=None, alarm_config=None) -> float:
    """Highest threshold that can produce an alarm inside ``valid_alarm_mask``."""
    config = normalize_alarm_config(alarm_config)
    smoothed = causal_smooth(scores, config["smoothing"])
    if smoothed.size == 0:
        return NO_ALARM_SCORE

    if valid_alarm_mask is None:
        valid_alarm_mask = np.ones(smoothed.size, dtype=bool)
    else:
        valid_alarm_mask = np.asarray(valid_alarm_mask, dtype=bool).ravel()
        if valid_alarm_mask.size != smoothed.size:
            valid_alarm_mask = np.zeros(smoothed.size, dtype=bool)

    valid_alarm_mask &= np.isfinite(smoothed)
    if not valid_alarm_mask.any():
        return NO_ALARM_SCORE

    min_consecutive = int(config["min_consecutive"])
    if min_consecutive <= 1:
        return float(np.max(smoothed[valid_alarm_mask]))

    best = NO_ALARM_SCORE
    for alarm_index in np.flatnonzero(valid_alarm_mask):
        start = alarm_index - min_consecutive + 1
        if start < 0:
            continue
        window = smoothed[start : alarm_index + 1]
        if window.size != min_consecutive or not np.all(np.isfinite(window)):
            continue
        best = max(best, float(np.min(window)))
    return best


def deadline_score_table(unrolled, w=DEADLINE_SECONDS, alarm_config=None) -> dict:
    """Per-shot deadline scores with shot IDs and the number of unrankable positives."""
    ids, labels, scores = [], [], []
    missing = 0
    for shot_id, item in unrolled.items():
        label = int(item.get("label_shot", 0))
        valid = positive_valid_mask(item, w) if label else None
        if label and not valid.any():
            missing += 1
        ids.append(shot_id)
        labels.append(label)
        scores.append(max_alarm_threshold_score(item["proba_shot"], valid, alarm_config))
    return {
        "shot_ids": ids,
        "labels": np.asarray(labels, dtype=int),
        "scores": np.asarray(scores, dtype=float),
        "n_disruptive_without_valid_landmark": missing,
        "w": float(w),
    }


def deadline_shot_scores(unrolled, w=DEADLINE_SECONDS, alarm_config=None):
    """Return ``(labels, scores)`` of the deadline shot scores, in ``unrolled`` order."""
    table = deadline_score_table(unrolled, w, alarm_config)
    return table["labels"], table["scores"]


def _finite_pairs(labels, scores):
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    valid = np.isfinite(scores)
    return labels[valid], scores[valid]


def safe_auroc(labels, scores) -> float:
    """ROC AUC over finite scores; NaN unless both classes are present."""
    labels, scores = _finite_pairs(labels, scores)
    if labels.size == 0 or np.unique(labels).size < 2:
        return math.nan
    return float(roc_auc_score(labels, scores))


def safe_auprc(labels, scores) -> float:
    """Average precision over finite scores; NaN unless both classes are present."""
    labels, scores = _finite_pairs(labels, scores)
    if labels.size == 0 or np.unique(labels).size < 2:
        return math.nan
    return float(average_precision_score(labels, scores))


def deadline_auroc(unrolled, w=DEADLINE_SECONDS, alarm_config=None) -> float:
    """Deadline AUROC. Items need ``proba_shot``, ``label_shot`` and remaining time.

    This is the checkpoint-selection metric (monitor split, ``w = 40 ms``).
    """
    labels, scores = deadline_shot_scores(unrolled, w, alarm_config)
    return safe_auroc(labels, scores)


def deadline_auprc(unrolled, w=DEADLINE_SECONDS, alarm_config=None) -> float:
    """Deadline AUPRC (average precision of the deadline shot scores)."""
    labels, scores = deadline_shot_scores(unrolled, w, alarm_config)
    return safe_auprc(labels, scores)


def deadline_ranking_metrics(unrolled, w=DEADLINE_SECONDS, alarm_config=None) -> dict:
    """Deadline AUROC/AUPRC with shot counts."""
    table = deadline_score_table(unrolled, w, alarm_config)
    labels, scores = table["labels"], table["scores"]
    return {
        "w": float(w),
        "alarm_config": normalize_alarm_config(alarm_config),
        "n": int(labels.size),
        "n_disruptive": int(np.sum(labels == 1)),
        "n_normal": int(np.sum(labels == 0)),
        "n_disruptive_without_valid_landmark": int(table["n_disruptive_without_valid_landmark"]),
        "auroc": safe_auroc(labels, scores),
        "auprc": safe_auprc(labels, scores),
    }


def _roc(labels, scores):
    if np.unique(labels).size < 2:
        return None
    return roc_curve(labels, scores, drop_intermediate=False)


def recall_at_normal_fpr(unrolled, w=DEADLINE_SECONDS, fprs=NORMAL_FPR_TARGETS, alarm_config=None) -> dict:
    """Shot-level recall at a normal-shot FPR, with the threshold chosen on the same data.

    Step interpolation: the largest TPR whose FPR does not exceed the target
    (ties: lower FPR, then higher threshold). Descriptive only (not deployable).
    """
    labels, scores = deadline_shot_scores(unrolled, w, alarm_config)
    curve = _roc(labels, scores)
    output = {"deployable": False, "interpolation": "step", "operating_points": []}
    for target in fprs:
        if not 0 <= float(target) <= 1:
            raise ValueError("normal-shot FPR targets must be in [0, 1]")
        point = {"target_fpr": float(target), "recall": math.nan,
                 "realized_fpr": math.nan, "threshold": math.nan}
        if curve is not None:
            fpr, tpr, thresholds = curve
            indices = np.flatnonzero(fpr <= target)
            best = max(indices, key=lambda i: (tpr[i], -fpr[i], thresholds[i]))
            point.update(recall=float(tpr[best]), realized_fpr=float(fpr[best]),
                         threshold=float(thresholds[best]))
        output["operating_points"].append(point)
    return output


def partial_auroc(unrolled, w=DEADLINE_SECONDS, max_fpr=PAUC_MAX_FPR, alarm_config=None) -> dict:
    """Partial AUROC over ``FPR <= max_fpr``: normalized area and McClish-standardized."""
    if not 0 < max_fpr <= 1:
        raise ValueError("max_fpr must be in (0, 1]")
    labels, scores = deadline_shot_scores(unrolled, w, alarm_config)
    curve = _roc(labels, scores)
    output = {"max_fpr": float(max_fpr), "deployable": False,
              "normalized": math.nan, "mcclish": math.nan}
    if curve is None:
        return output
    fpr, tpr, _ = curve
    stop = np.searchsorted(fpr, max_fpr, side="right")
    xs, ys = fpr[:stop], tpr[:stop]
    if xs[-1] < max_fpr:
        ys = np.append(ys, np.interp(max_fpr, fpr[stop - 1:stop + 1], tpr[stop - 1:stop + 1]))
        xs = np.append(xs, max_fpr)
    output["normalized"] = float(auc(xs, ys) / max_fpr)
    output["mcclish"] = float(roc_auc_score(labels, scores, max_fpr=max_fpr))
    return output
