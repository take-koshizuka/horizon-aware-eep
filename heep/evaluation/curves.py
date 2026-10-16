"""Recall-FAR curves and multi-deadline analyses.

Ported from ``fusion-dp/safe_time_validation.py``
(``compute_exact_far_operating_points``), ``src/disruptionbench/paper_metrics.py``
(``recall_far_curve``, ``recall_at_far``, ``resample_far_curve``),
``scripts/paper_revision/compute_posthoc_metrics.py`` (per-deadline ranking) and
``scripts/paper_revision/multi_deadline_alarm_eval.py`` (validation-calibrated
policies at other deadlines).

The Recall-FAR curve sweeps the threshold over every exact alarm transition
level of the *test* scores (plus a no-alarm sentinel) with the validation-chosen
post-processing fixed, and records (FAR per 24 h, deadline recall) at each level.
It uses test labels and is descriptive only. For averaging over seeds each curve
is resampled on a common logarithmic FAR grid (``logspace(0, 4, 200)``): the
largest recall whose FAR does not exceed the grid value (0 below the first point).
"""

from __future__ import annotations

import math

import numpy as np

from heep.evaluation.alarms import (
    duration_seconds,
    effective_alarm_scores,
    normalize_alarm_config,
    run_interval_thresholds,
)
from heep.evaluation.deadlines import event_sequences
from heep.evaluation.policy import _sweep_metrics, calibrate, event_metrics, fixed_policy_metrics
from heep.evaluation.protocol import (
    DEADLINE_SECONDS,
    MULTI_DEADLINES,
    NORMAL_FPR_TARGETS,
    PAPER_ALARM_CONFIG,
    PRIMARY_BUDGET,
)
from heep.evaluation.ranking import deadline_ranking_metrics, partial_auroc, recall_at_normal_fpr


def far_grid() -> np.ndarray:
    """Common FAR grid (alarms per 24 h) used to resample Recall-FAR curves."""
    return np.logspace(0, 4, 200)


def exact_far_operating_points(sequences, far_limits, alarm_config=None, return_curve=False,
                               allow_empty_deadline=False):
    """Exact threshold sweep over all alarm transition levels (``cooldown = 0``).

    Returns ``(selected_by_limit, diagnostics)``: for each FAR limit the maximum
    recall operating point with ``FAR <= limit`` (ties: precision, lower FAR,
    higher threshold; minimum-FAR fallback), recomputed with :func:`event_metrics`.
    ``return_curve=True`` adds every sweep state as ``diagnostics["curve"]``.
    """
    config = normalize_alarm_config(alarm_config)
    if config["cooldown"] != 0:
        raise ValueError("exact threshold search currently requires cooldown=0")
    limits = []
    for value in far_limits:
        value = float(value)
        if not np.isfinite(value) or value < 0.0:
            raise ValueError("far_limits must contain finite non-negative values")
        if value not in limits:
            limits.append(value)

    # Event types: normal runs, positive runs, deadline hits, normal shots with
    # any alarm, positive shots with any alarm.
    threshold_chunks, type_chunks, delta_chunks = [], [], []
    event_count = 0
    normal_count = 0
    normal_observation_seconds = 0.0

    def append_events(thresholds, event_type, delta):
        thresholds = np.asarray(thresholds, dtype=float).ravel()
        if thresholds.size == 0:
            return
        threshold_chunks.append(thresholds)
        type_chunks.append(np.full(thresholds.size, event_type, dtype=np.int8))
        delta_chunks.append(np.full(thresholds.size, delta, dtype=np.int8))

    for sequence in sequences:
        probabilities = np.asarray(sequence["probabilities"], dtype=float).ravel()
        times = np.asarray(sequence.get("time", np.arange(probabilities.size)), dtype=float).ravel()
        if probabilities.size != times.size:
            raise ValueError("probabilities and time must have equal length")
        is_positive = bool(sequence["label"])
        if is_positive:
            event_count += 1
            deadline = int(sequence["deadline"])
            if not (0 <= deadline < probabilities.size) and not (allow_empty_deadline and deadline == -1):
                raise ValueError("positive sequence requires 0 <= deadline < length")
        else:
            normal_count += 1
            normal_observation_seconds += duration_seconds(times)

        effective = effective_alarm_scores(probabilities, config)
        additions, removals = run_interval_thresholds(effective)
        run_event_type = 1 if is_positive else 0
        append_events(additions, run_event_type, 1)
        append_events(removals, run_event_type, -1)
        if effective.size == 0:
            continue
        append_events([float(np.max(effective))], 4 if is_positive else 3, 1)
        if is_positive:
            eligible_count = deadline - config["min_consecutive"] + 2
            if eligible_count > 0:
                append_events([float(np.max(effective[:eligible_count]))], 2, 1)

    if threshold_chunks:
        event_thresholds = np.concatenate(threshold_chunks)
        event_types = np.concatenate(type_chunks)
        event_deltas = np.concatenate(delta_chunks)
        order = np.argsort(event_thresholds, kind="stable")[::-1]
        event_thresholds = event_thresholds[order]
        event_types = event_types[order]
        event_deltas = event_deltas[order]
        no_alarm_threshold = float(np.nextafter(float(event_thresholds[0]), math.inf))
    else:
        event_thresholds = np.asarray([], dtype=float)
        event_types = np.asarray([], dtype=np.int8)
        event_deltas = np.asarray([], dtype=np.int8)
        no_alarm_threshold = 1.0

    totals = (event_count, normal_count, normal_observation_seconds / 3600.0)
    state = np.zeros(5, dtype=np.int64)
    best_feasible = {limit: None for limit in limits}
    best_fallback = None
    evaluated_state_count = 0
    transition_level_count = 0
    curve = [] if return_curve else None

    def consider(threshold):
        nonlocal best_fallback, evaluated_state_count
        evaluated_state_count += 1
        metrics = _sweep_metrics(state, threshold, totals)
        if curve is not None:
            curve.append({key: metrics[key] for key in
                          ("threshold", "deadline_recall", "deadline_precision", "far_per_24h")})
        fallback_key = (metrics["far_per_24h"], -metrics["deadline_recall"],
                        -metrics["deadline_precision"], -metrics["threshold"])
        if best_fallback is None or fallback_key < best_fallback[0]:
            best_fallback = (fallback_key, metrics)
        for limit in limits:
            if metrics["far_per_24h"] > limit:
                continue
            feasible_key = (-metrics["deadline_recall"], -metrics["deadline_precision"],
                            metrics["far_per_24h"], -metrics["threshold"])
            current = best_feasible[limit]
            if current is None or feasible_key < current[0]:
                best_feasible[limit] = (feasible_key, metrics)

    consider(no_alarm_threshold)
    start = 0
    while start < event_thresholds.size:
        threshold = float(event_thresholds[start])
        end = start + 1
        while end < event_thresholds.size and event_thresholds[end] == threshold:
            end += 1
        state += np.bincount(event_types[start:end], weights=event_deltas[start:end],
                             minlength=5).astype(np.int64)
        if np.any(state < 0) or state[0] < state[3] or state[1] < state[4] or state[2] > state[4]:
            raise AssertionError("invalid exact threshold sweep state")
        transition_level_count += 1
        consider(threshold)
        start = end

    selected_thresholds = {limit: float((best_feasible[limit] or best_fallback)[1]["threshold"])
                           for limit in limits}
    recomputed = {threshold: event_metrics(sequences, threshold, config, allow_empty_deadline)
                  for threshold in set(selected_thresholds.values())}
    selected = {limit: recomputed[threshold] for limit, threshold in selected_thresholds.items()}
    diagnostics = {
        "search_kind": "exact_alarm_transition_event_sweep",
        "alarm_config": config,
        "transition_level_count": int(transition_level_count),
        "evaluated_state_count": int(evaluated_state_count),
        "event_update_count": int(event_thresholds.size),
        "no_alarm_threshold": float(no_alarm_threshold),
        "selected_thresholds": selected_thresholds,
        "normal_observation_hours": float(totals[2]),
    }
    if curve is not None:
        diagnostics["curve"] = curve
    return selected, diagnostics


def recall_far_curve(unrolled, w=DEADLINE_SECONDS, alarm_config=None) -> dict:
    """Every exact (threshold, recall, precision, FAR) state of the test scores."""
    _, diagnostics = exact_far_operating_points(
        event_sequences(unrolled, w), [], alarm_config, return_curve=True, allow_empty_deadline=True)
    return {"deployable": False, "search_method": "exact_event_sweep", "w": float(w), **diagnostics}


def recall_at_far(curve, far_limits) -> dict:
    """Largest recall on a curve with ``FAR <= limit`` (ties as in calibration)."""
    points = curve["curve"] if isinstance(curve, dict) else curve
    limits = far_limits.items() if isinstance(far_limits, dict) else [(str(v), v) for v in far_limits]
    result = {}
    for name, limit in limits:
        if not math.isfinite(float(limit)) or float(limit) < 0:
            raise ValueError("FAR limits must be finite and non-negative")
        feasible = [point for point in points if point["far_per_24h"] <= limit]
        if not feasible:
            result[str(name)] = {"far_limit": float(limit), "status": "no_feasible_point", "deployable": False}
            continue
        selected = min(feasible, key=lambda p: (-p["deadline_recall"], -p["deadline_precision"],
                                                p["far_per_24h"], -p["threshold"]))
        result[str(name)] = {**selected, "far_limit": float(limit), "deployable": False}
    return result


def resample_far_curve(curve, grid=None) -> dict:
    """Maximum attainable recall under each FAR grid value (no interpolation)."""
    grid = far_grid() if grid is None else np.asarray(grid, dtype=float)
    points = curve["curve"] if isinstance(curve, dict) else curve
    finite = sorted((p["far_per_24h"], p["deadline_recall"]) for p in points if math.isfinite(p["far_per_24h"]))
    if not finite:
        return {"far_per_24h": grid.tolist(), "recall": [math.nan] * len(grid), "deployable": False}
    xs, ys = np.asarray(finite).T
    ys = np.maximum.accumulate(ys)
    indices = np.searchsorted(xs, grid, side="right") - 1
    values = np.where(indices >= 0, ys[np.maximum(indices, 0)], 0.0)
    return {"far_per_24h": grid.tolist(), "recall": values.tolist(), "deployable": False}


def average_resampled_curves(resampled) -> dict:
    """Mean, minimum and maximum recall over seeds of resampled curves."""
    resampled = list(resampled)
    if not resampled:
        raise ValueError("no curves to average")
    xs = np.asarray(resampled[0]["far_per_24h"], dtype=float)
    for curve in resampled[1:]:
        if not np.array_equal(np.asarray(curve["far_per_24h"], dtype=float), xs):
            raise ValueError("curves were resampled on different FAR grids")
    ys = np.asarray([curve["recall"] for curve in resampled], dtype=float)
    return {"far_per_24h": xs.tolist(), "mean": ys.mean(axis=0).tolist(),
            "min": ys.min(axis=0).tolist(), "max": ys.max(axis=0).tolist(), "n_curves": len(resampled)}


def multi_deadline_ranking(unrolled, deadlines=MULTI_DEADLINES, alarm_config=None,
                           fprs=NORMAL_FPR_TARGETS) -> dict:
    """Deadline ranking metrics (AUROC, AUPRC, recall at FPR, pAUC) for several ``w``."""
    output = {}
    for w in deadlines:
        output[f"{float(w):.3f}"] = {
            "ranking": deadline_ranking_metrics(unrolled, w, alarm_config),
            "recall_at_normal_fpr": recall_at_normal_fpr(unrolled, w, fprs, alarm_config),
            "partial_auroc": partial_auroc(unrolled, w, alarm_config=alarm_config),
        }
    return output


def multi_deadline_auprc(unrolled, deadlines=MULTI_DEADLINES, alarm_config=None) -> dict:
    """``{"0.010": auprc, ...}`` for the multi-deadline table."""
    return {key: value["ranking"]["auprc"]
            for key, value in multi_deadline_ranking(unrolled, deadlines, alarm_config).items()}


def multi_deadline_policy(calibration_unrolled, test_unrolled, far_limits, deadlines=MULTI_DEADLINES,
                          alarm_config=None, budget=PRIMARY_BUDGET) -> dict:
    """Validation-calibrated policy (one budget) and its test metrics at each deadline."""
    config = normalize_alarm_config(PAPER_ALARM_CONFIG if alarm_config is None else alarm_config)
    if isinstance(far_limits, str):
        from heep.evaluation.protocol import far_limits as device_limits
        far_limits = device_limits(far_limits)
    limit = {budget: float(far_limits[budget])}
    output = {}
    for w in deadlines:
        point = calibrate(calibration_unrolled, limit, w, config)["operating_points"][budget]
        output[f"{float(w):.3f}"] = {
            "threshold_selection_split": "calibration",
            "calibration": point,
            "test": fixed_policy_metrics(test_unrolled, point["threshold"], w, point["alarm_config"]),
        }
    return output
