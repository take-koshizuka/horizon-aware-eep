"""Fixed alarm policy: event metrics, threshold candidates and FAR-budget calibration.

Ported from

* ``fusion-dp/safe_time_validation.py``: ``compute_test_metrics_from_sequences``
  (here :func:`event_metrics`), ``compute_validation_metrics`` (here
  :func:`selection_metrics`), ``select_alarm_configuration_from_candidates``
  (here :func:`select_operating_point`), ``_exact_sweep_metrics``;
* ``scripts/calibrate_fusiondp_threshold.py``: ``_sample_score_thresholds`` and
  ``build_threshold_candidates_from_predictions`` (here
  :func:`threshold_candidates`) and the calibration loop of ``main``;
* ``scripts/paper_revision/calibration_policy.py`` (``select_policy``) and
  ``scripts/paper_revision/cached_calibration.py`` (``ThresholdIndex``);
* ``src/disruptionbench/paper_metrics.py``: ``fixed_policy_metrics`` and
  ``warning_time_distribution``.

Definitions (alarm events from :mod:`heep.evaluation.alarms`, deadlines from
:mod:`heep.evaluation.deadlines`):

* a disruptive shot is detected (one true alarm) iff an alarm occurs at or
  before its inclusive deadline index; there is no lower time bound;
* every other alarm event (normal shots, late or duplicate alarms on disruptive
  shots) is a false alarm;
* Deadline recall = hits / disruptive shots, alarm precision =
  hits / (hits + false alarms), F1 = 2PR / (P + R) (NaN when undefined);
* FAR per 24 h = alarms on normal shots / ``D_0`` * 24 h, where ``D_0`` sums the
  durations of normal shots including their final sampling interval;
* normal-shot FPR (``sequence_fpr``) = fraction of normal shots with an alarm.

Calibration picks, on the calibration split, the candidate threshold with the
largest deadline recall subject to ``FAR <= C``; ties: higher alarm precision,
lower FAR, higher threshold. If no candidate is feasible, the minimum-FAR
candidate is kept (ties: recall, precision, higher threshold).
"""

from __future__ import annotations

import math

import numpy as np

from heep.evaluation.alarms import (
    alarm_events,
    causal_smooth,
    duration_seconds,
    effective_alarm_scores,
    normalize_alarm_config,
    run_interval_thresholds,
)
from heep.evaluation.deadlines import event_sequences, positive_valid_mask, warning_time_array
from heep.evaluation.protocol import (
    CONFIGURED_THRESHOLDS,
    DEADLINE_SECONDS,
    FAR_LIMITS,
    MAX_AUTO_THRESHOLD_CANDIDATES,
    PAPER_ALARM_CONFIG,
    WARNING_EARLY_TIMES,
)


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else math.nan


def _delay_summary(values, prefix):
    if not values:
        return {f"{prefix}_median": math.nan, f"{prefix}_p95": math.nan}
    values = np.asarray(values, dtype=float)
    return {f"{prefix}_median": float(np.median(values)),
            f"{prefix}_p95": float(np.percentile(values, 95))}


def event_metrics(sequences, threshold, alarm_config=None, allow_empty_deadline=False) -> dict:
    """Alarm-event metrics of a fixed threshold over event sequences.

    ``sequences`` come from :func:`heep.evaluation.deadlines.event_sequences`.
    ``allow_empty_deadline`` admits ``deadline == -1`` (disruptive shot without an
    eligible landmark; it counts as an undetected event). Undefined ratios are NaN.
    """
    event_count = 0
    deadline_hit_count = 0
    late_only_event_count = 0
    false_alarm_count = 0
    normal_false_alarm_count = 0
    duplicate_alarm_count = 0
    normal_sequence_count = 0
    normal_sequences_with_alarm = 0
    normal_observation_seconds = 0.0
    deadline_margins_seconds = []

    for sequence in sequences:
        probabilities = np.asarray(sequence["probabilities"], dtype=float).ravel()
        times = np.asarray(sequence.get("time", np.arange(probabilities.size)), dtype=float).ravel()
        if probabilities.size != times.size:
            raise ValueError("probabilities and time must have equal length")
        alarms = alarm_events(probabilities, threshold, alarm_config)

        if not bool(sequence["label"]):
            normal_sequence_count += 1
            normal_observation_seconds += duration_seconds(times)
            false_alarm_count += len(alarms)
            normal_false_alarm_count += len(alarms)
            if alarms:
                normal_sequences_with_alarm += 1
            continue

        event_count += 1
        deadline = int(sequence["deadline"])
        if not (0 <= deadline < probabilities.size) and not (allow_empty_deadline and deadline == -1):
            raise ValueError("positive sequence requires 0 <= deadline < length")

        deadline_alarms = [alarm for alarm in alarms if alarm <= deadline]
        late_alarms = [alarm for alarm in alarms if alarm > deadline]
        if deadline_alarms:
            deadline_hit_count += 1
            first_alarm = deadline_alarms[0]
            deadline_margins_seconds.append(max(0.0, float(times[deadline] - times[first_alarm])))
            event_false_alarms = len(deadline_alarms) - 1 + len(late_alarms)
            duplicates = event_false_alarms
        else:
            event_false_alarms = len(late_alarms)
            duplicates = max(0, len(late_alarms) - 1)
            if late_alarms:
                late_only_event_count += 1
        duplicate_alarm_count += duplicates
        false_alarm_count += event_false_alarms

    normal_observation_hours = normal_observation_seconds / 3600.0
    deadline_recall = _ratio(deadline_hit_count, event_count)
    deadline_precision = _ratio(deadline_hit_count, deadline_hit_count + false_alarm_count)
    deadline_f1 = (
        2.0 * deadline_precision * deadline_recall / (deadline_precision + deadline_recall)
        if np.isfinite(deadline_precision) and np.isfinite(deadline_recall)
        and deadline_precision + deadline_recall > 0
        else math.nan
    )
    metrics = {
        "threshold": float(threshold),
        "alarm_config": normalize_alarm_config(alarm_config),
        "deadline_recall": deadline_recall,
        "deadline_precision": deadline_precision,
        "deadline_f1": deadline_f1,
        "far_per_24h": _ratio(normal_false_alarm_count, normal_observation_hours) * 24.0,
        "sequence_fpr": _ratio(normal_sequences_with_alarm, normal_sequence_count),
        "late_only_event_rate": _ratio(late_only_event_count, event_count),
        "event_count": event_count,
        "deadline_hit_count": deadline_hit_count,
        "deadline_missed_event_count": event_count - deadline_hit_count,
        "late_only_event_count": late_only_event_count,
        "false_alarm_count": false_alarm_count,
        "normal_false_alarm_count": normal_false_alarm_count,
        "duplicate_alarm_count": duplicate_alarm_count,
        "normal_sequence_count": normal_sequence_count,
        "normal_sequences_with_alarm": normal_sequences_with_alarm,
        "normal_observation_hours": float(normal_observation_hours),
    }
    metrics.update(_delay_summary(deadline_margins_seconds, "deadline_margin_seconds"))
    return metrics


def selection_metrics(metrics) -> dict:
    """Copy of event metrics with the conventions used for selection.

    Undefined recall, precision and F1 become 0, undefined FAR becomes +inf
    (``compute_validation_metrics`` of the original code).
    """
    output = dict(metrics)
    for key in ("deadline_recall", "deadline_precision", "deadline_f1"):
        if not np.isfinite(output[key]):
            output[key] = 0.0
    if not np.isfinite(output["far_per_24h"]):
        output["far_per_24h"] = math.inf
    if "deadline_margin_seconds_p95" in output and not np.isfinite(output["deadline_margin_seconds_p95"]):
        output["deadline_margin_seconds_p95"] = 0.0
    return output


def reported_f1(metrics) -> float:
    """Deadline F1 with the paper's reporting convention.

    F1 is set to 0 when disruptive shots exist but none is detected (the
    precision/recall formula is undefined there); otherwise the stored value.
    """
    f1 = metrics["deadline_f1"]
    if (f1 is None or not math.isfinite(f1)) and metrics["event_count"] and metrics["deadline_hit_count"] == 0:
        return 0.0
    return f1


def _sample_score_thresholds(scores, max_candidates):
    scores = np.asarray(scores, dtype=float).ravel()
    scores = scores[np.isfinite(scores)]
    scores = scores[(scores >= 0.0) & (scores <= 1.0)]
    if scores.size == 0 or max_candidates <= 0:
        return []
    unique = np.unique(scores)
    if unique.size <= max_candidates:
        sampled = unique
    else:
        quantile_count = max(1, max_candidates // 2)
        tail_count = max_candidates - quantile_count
        quantiles = np.quantile(scores, np.linspace(0.0, 1.0, quantile_count), method="nearest")
        tail = unique[-tail_count:] if tail_count > 0 else np.asarray([], dtype=float)
        sampled = np.unique(np.concatenate([quantiles, tail]))
    nudged = np.nextafter(sampled, 1.0)
    sampled = np.concatenate([sampled, nudged])
    sampled = sampled[np.isfinite(sampled)]
    sampled = sampled[(sampled >= 0.0) & (sampled <= 1.0)]
    return [float(value) for value in np.unique(sampled)]


def threshold_candidates(
    sequences,
    configured_thresholds=CONFIGURED_THRESHOLDS,
    alarm_config=None,
    max_auto_candidates=MAX_AUTO_THRESHOLD_CANDIDATES,
) -> list[float]:
    """Calibration threshold grid: configured values plus prediction-derived levels.

    The automatic part samples at most ``max_auto_candidates`` distinct smoothed
    score levels in ``[0, 1]`` (all of them if there are fewer; otherwise half as
    multiplicity-weighted nearest quantiles and half as the largest unique values)
    and adds ``nextafter(level, 1)`` for each, so that both sides of every
    ``>=`` transition are represented. Hence up to ``2 * max_auto_candidates + len(configured)``
    thresholds.
    """
    configured = [float(threshold) for threshold in configured_thresholds]
    smoothing = normalize_alarm_config(alarm_config)["smoothing"]
    chunks = [causal_smooth(sequence["probabilities"], smoothing) for sequence in sequences]
    scores = np.concatenate(chunks) if chunks else np.asarray([])
    auto = _sample_score_thresholds(scores, int(max_auto_candidates))
    thresholds = np.asarray(configured + auto, dtype=float)
    thresholds = thresholds[np.isfinite(thresholds)]
    thresholds = thresholds[(thresholds >= 0.0) & (thresholds <= 1.0)]
    return [float(value) for value in np.unique(thresholds)]


def select_operating_point(candidates, far_limit) -> dict:
    """Best deadline-recall candidate under ``far_per_24h <= far_limit``."""
    if not candidates:
        raise ValueError("candidates must not be empty")
    feasible = [m for m in candidates if m["far_per_24h"] <= float(far_limit)]
    if feasible:
        return min(feasible, key=lambda m: (-m["deadline_recall"], -m["deadline_precision"],
                                            m["far_per_24h"], -m["threshold"]))
    return min(candidates, key=lambda m: (m["far_per_24h"], -m["deadline_recall"],
                                          -m["deadline_precision"], -m["threshold"]))


def _sweep_metrics(state, threshold, totals):
    """Selection metrics from the sufficient statistics of one threshold."""
    normal_runs, positive_runs, hits, normal_active, positive_active = state
    event_count, _, normal_observation_hours = totals
    false_alarms = normal_runs + positive_runs - hits
    recall = _ratio(hits, event_count)
    precision = _ratio(hits, hits + false_alarms)
    far_per_24h = _ratio(normal_runs, normal_observation_hours) * 24.0
    return {
        "threshold": float(threshold),
        "deadline_recall": recall if np.isfinite(recall) else 0.0,
        "deadline_precision": precision if np.isfinite(precision) else 0.0,
        "far_per_24h": far_per_24h if np.isfinite(far_per_24h) else math.inf,
        "normal_false_alarm_count": int(normal_runs),
        "false_alarm_count": int(false_alarms),
        "deadline_hit_count": int(hits),
        "normal_sequences_with_alarm": int(normal_active),
        "positive_sequences_with_alarm": int(positive_active),
    }


class ThresholdIndex:
    """Exact per-shot alarm statistics for fast threshold sweeps (``cooldown = 0``).

    For each shot the score levels at which an alarm run starts or merges, the
    largest effective score and (disruptive shots) the largest effective score at
    an alarm index ``<= deadline`` are stored. Alarm counts, hits and normal shots
    with alarms at any threshold then follow from binary searches. Optional
    integer ``counts`` weight shots (shot bootstrap).
    """

    def __init__(self, sequences, alarm_config=None):
        self.config = normalize_alarm_config(alarm_config)
        if self.config["cooldown"] != 0:
            raise ValueError("threshold index requires cooldown=0")
        self.sequences = list(sequences)
        self.labels = np.asarray([int(s["label"]) for s in self.sequences], dtype=int)
        self.hours = np.asarray([0 if s["label"] else duration_seconds(s["time"]) / 3600
                                 for s in self.sequences])
        seconds = 0.0
        for sequence in self.sequences:
            if not sequence["label"]:
                seconds += duration_seconds(sequence["time"])
        self.normal_observation_hours = seconds / 3600.0
        self.intervals = []
        for sequence in self.sequences:
            effective = effective_alarm_scores(sequence["probabilities"], self.config)
            additions, removals = run_interval_thresholds(effective)
            n_eligible = sequence["deadline"] - self.config["min_consecutive"] + 2
            deadline_max = (float(np.max(effective[:n_eligible]))
                            if sequence["label"] and n_eligible > 0 and effective.size else -math.inf)
            maximum = float(np.max(effective)) if effective.size else -math.inf
            self.intervals.append((np.sort(additions), np.sort(removals), deadline_max, maximum))

    @classmethod
    def from_unrolled(cls, unrolled, alarm_config=None, w=DEADLINE_SECONDS, *, sort_ids=True):
        """Build from unrolled predictions; shots ordered by ``str(shot_id)`` by default."""
        ids = sorted(unrolled, key=str) if sort_ids else list(unrolled)
        index = cls(event_sequences({key: unrolled[key] for key in ids}, w), alarm_config)
        index.ids = ids
        return index

    def metrics(self, thresholds, counts=None) -> list[dict]:
        """Selection metrics at each threshold (optionally with shot multiplicities)."""
        thresholds = np.asarray(thresholds, dtype=float).ravel()
        weighted = counts is not None
        counts = np.ones(len(self.sequences), dtype=int) if counts is None else np.asarray(counts, dtype=int)
        if counts.shape != (len(self.sequences),) or np.any(counts < 0):
            raise ValueError("counts must be nonnegative with one entry per shot")
        state = np.zeros((len(thresholds), 5), dtype=np.int64)
        for label, count, (adds, removes, deadline_max, maximum) in zip(self.labels, counts, self.intervals):
            if not count:
                continue
            runs = ((len(adds) - np.searchsorted(adds, thresholds, side="left"))
                    - (len(removes) - np.searchsorted(removes, thresholds, side="left")))
            state[:, label] += count * runs
            state[:, 4 if label else 3] += count * (thresholds <= maximum)
            if label:
                state[:, 2] += count * (thresholds <= deadline_max)
        # Unweighted sums use the same accumulation as event_metrics.
        hours = float(counts @ self.hours) if weighted else self.normal_observation_hours
        totals = (int(counts @ self.labels), int(counts @ (1 - self.labels)), hours)
        results = []
        for threshold, value in zip(thresholds, state):
            result = _sweep_metrics(value, threshold, totals)
            hit = result["deadline_hit_count"]
            denominator = totals[0] + hit + result["false_alarm_count"]
            result.update({"alarm_config": self.config, "event_count": totals[0],
                           "normal_sequence_count": totals[1], "normal_observation_hours": totals[2],
                           "deadline_f1": 2 * hit / denominator if denominator else 0.0})
            results.append(result)
        return results


def _resolve_far_limits(far_limits):
    if isinstance(far_limits, str):
        return dict(FAR_LIMITS[far_limits.lower()])
    if isinstance(far_limits, dict):
        return {str(name): float(value) for name, value in far_limits.items()}
    return {str(float(value)): float(value) for value in far_limits}


def calibrate(
    unrolled,
    far_limits,
    w=DEADLINE_SECONDS,
    alarm_config=None,
    *,
    configured_thresholds=CONFIGURED_THRESHOLDS,
    max_auto_candidates=MAX_AUTO_THRESHOLD_CANDIDATES,
    search="auto",
) -> dict:
    """Calibrate one threshold per FAR budget on calibration-split predictions.

    ``far_limits`` is a machine name, a ``{name: limit}`` dict or a list of limits.
    ``search="index"`` evaluates the candidates with :class:`ThresholdIndex`
    (``cooldown = 0`` only); ``search="direct"`` regenerates the alarms for every
    candidate; ``"auto"`` uses the index whenever ``cooldown = 0``. Both give
    identical selection metrics.
    """
    config = normalize_alarm_config(PAPER_ALARM_CONFIG if alarm_config is None else alarm_config)
    limits = _resolve_far_limits(far_limits)
    sequences = event_sequences(unrolled, w)
    thresholds = threshold_candidates(sequences, configured_thresholds, config, max_auto_candidates)
    if search == "auto":
        search = "index" if config["cooldown"] == 0 else "direct"
    if search == "index":
        candidates = ThresholdIndex(sequences, config).metrics(thresholds)
    elif search == "direct":
        candidates = [selection_metrics(event_metrics(sequences, t, config, allow_empty_deadline=True))
                      for t in thresholds]
    else:
        raise ValueError("search must be 'auto', 'index' or 'direct'")
    points = {}
    for name, limit in limits.items():
        chosen = select_operating_point(candidates, limit)
        full = selection_metrics(event_metrics(sequences, chosen["threshold"], config, allow_empty_deadline=True))
        points[name] = {
            "far_limit": float(limit),
            "far_constraint": name,
            "far_constraint_satisfied": bool(full["far_per_24h"] <= float(limit)),
            "threshold": float(chosen["threshold"]),
            "alarm_config": config,
            "calibration_metrics": full,
        }
    return {
        "w": float(w),
        "alarm_config": config,
        "configured_thresholds": [float(v) for v in configured_thresholds],
        "max_auto_threshold_candidates": int(max_auto_candidates),
        "n_threshold_candidates": len(thresholds),
        "operating_points": points,
    }


def fixed_policy_metrics(unrolled, threshold, w=DEADLINE_SECONDS, alarm_config=None) -> dict:
    """Event metrics of a frozen threshold on unrolled predictions at deadline ``w``."""
    return event_metrics(event_sequences(unrolled, w), threshold, alarm_config, allow_empty_deadline=True)


def warning_time_distribution(unrolled, threshold, w=DEADLINE_SECONDS, alarm_config=None,
                              early_times=WARNING_EARLY_TIMES) -> dict:
    """Warning time (remaining time at the first successful alarm) of detected shots.

    Statistics are conditional on successfully detected disruptive shots.
    ``before_onset_fraction`` needs an explicit ``onset`` index in the items and
    is NaN otherwise.
    """
    rows, warnings, before_onset, first_fraction = [], [], [], []
    for shot_id, item in unrolled.items():
        if not int(item.get("label_shot", 0)):
            continue
        scores = np.asarray(item["proba_shot"], dtype=float).ravel()
        times = np.asarray(item["time_shot"], dtype=float).ravel()
        alarms = alarm_events(scores, threshold, alarm_config)
        valid = positive_valid_mask(item, w)
        success = next((i for i in alarms if valid[i]), None)
        row = {"shot_id": str(shot_id), "t_first": float(times[alarms[0]]) if alarms else None,
               "t_success": float(times[success]) if success is not None else None,
               "warning_seconds": None}
        if success is not None:
            warning = float(warning_time_array(item, len(scores))[success])
            warnings.append(warning)
            row["warning_seconds"] = warning
            first_fraction.append(bool(times[success] <= times[0] + 0.1 * (times[-1] - times[0])))
            onset = item.get("onset")
            if onset is not None and 0 <= int(onset) < len(times):
                before_onset.append(bool(success < int(onset)))
        rows.append(row)
    values = np.asarray(warnings, dtype=float)
    result = {
        "shots": rows, "n_disruptive": len(rows), "n_success": len(warnings),
        "conditioning": "successful_disruptive_shots", "n_success_with_onset": len(before_onset),
        "before_onset_fraction": float(np.mean(before_onset)) if before_onset else math.nan,
        "alarm_in_first_fraction": float(np.mean(first_fraction)) if first_fraction else math.nan,
        "early_fraction": {str(t): float(np.mean(values > t)) if len(values) else math.nan for t in early_times},
        "cdf": {"warning_seconds": np.sort(values).tolist(),
                "probability": (np.arange(1, len(values) + 1) / len(values)).tolist() if len(values) else []},
    }
    for key, q in (("p10", 10), ("q25", 25), ("median", 50), ("q75", 75), ("p90", 90)):
        result[key] = float(np.percentile(values, q)) if len(values) else math.nan
    result["iqr"] = result["q75"] - result["q25"]
    return result
