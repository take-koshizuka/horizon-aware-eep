"""Unit tests of the evaluation definitions on small hand-made score sequences."""

from __future__ import annotations

import math

import numpy as np
import pytest

from heep.evaluation import alarms, bootstrap, curves, deadlines, policy, ranking, selection
from heep.evaluation.protocol import FAR_LIMITS, far_limits
from heep.evaluation.synthetic import make_unrolled, perturb

DT = 0.005


def item(scores, label, offset=0.001, t0=0.0):
    scores = np.asarray(scores, dtype=float)
    n = scores.size
    time = t0 + DT * np.arange(n)
    remaining = DT * (n - 1 - np.arange(n)) + offset if label else np.full(n, np.inf)
    return {"proba_shot": scores, "time_shot": time, "time_until_disrupt": remaining.copy(),
            "warning_time_until_disrupt": remaining.copy(), "label_shot": int(label)}


def test_alarm_operator():
    scores = [0.1, 0.6, 0.7, 0.2, 0.8, 0.9, 0.95, 0.1]
    assert alarms.alarm_events(scores, 0.5) == [1, 4]
    assert alarms.alarm_events(scores, 0.6) == [1, 4]  # ">=" threshold
    assert alarms.alarm_events(scores, 0.96) == []
    assert alarms.alarm_events(scores, 0.5, {"min_consecutive": 2}) == [2, 5]
    assert alarms.alarm_events(scores, 0.5, {"cooldown": 3}) == [1, 5]
    np.testing.assert_allclose(alarms.causal_smooth(scores, 2),
                               [0.1, 0.35, 0.65, 0.45, 0.5, 0.85, 0.925, 0.525])
    assert alarms.alarm_events(scores, 0.5, {"smoothing": 2}) == [2, 4]
    assert alarms.normalize_alarm_config(None) == {"smoothing": 1, "min_consecutive": 1, "cooldown": 0}
    with pytest.raises(ValueError):
        alarms.normalize_alarm_config({"min_consecutive": 0})


def test_exact_levels_reproduce_alarm_counts():
    rng = np.random.default_rng(0)
    sequences = [rng.uniform(0, 1, 40) for _ in range(5)]
    levels = alarms.exact_alarm_transition_levels(sequences)
    # Between consecutive levels the alarm events never change.
    for upper, lower in zip(levels[:-1], levels[1:]):
        middle = 0.5 * (upper + lower)
        for scores in sequences:
            assert alarms.alarm_events(scores, middle) == alarms.alarm_events(scores, upper)


def test_duration_includes_final_interval():
    assert alarms.duration_seconds([0.0, 0.005, 0.010]) == pytest.approx(0.015)
    assert alarms.duration_seconds([1.0]) == 0.0


def test_deadline_index_and_missing_landmark():
    shot = item(np.zeros(10), 1)  # remaining = (9 - i) * 5 ms + 1 ms
    assert deadlines.event_sequences({"a": shot}, 0.040)[0]["deadline"] == 1
    assert deadlines.event_sequences({"a": shot}, 0.046)[0]["deadline"] == 0
    assert deadlines.event_sequences({"a": shot}, 0.050)[0]["deadline"] == -1
    # Exactly at the deadline is still valid (relative tolerance).
    exact = item(np.zeros(3), 1, offset=0.0)  # remaining 10, 5, 0 ms
    assert deadlines.event_sequences({"a": exact}, 0.005)[0]["deadline"] == 1


def test_event_metrics_by_hand():
    unrolled = {
        "A": item([0.1, 0.6, 0.1, 0.1, 0.7, 0.8, 0.1, 0.1, 0.1, 0.1], 0),
        "B": item([0.1] * 10, 0),
        "C": item([0.9, 0.2, 0.2, 0.2, 0.2, 0.9, 0.9, 0.1, 0.1, 0.1], 1),  # deadline index 1
        "D": item([0.1] * 8 + [0.9, 0.9], 1),
    }
    metrics = policy.fixed_policy_metrics(unrolled, 0.5, 0.040)
    assert metrics["event_count"] == 2 and metrics["deadline_hit_count"] == 1
    assert metrics["false_alarm_count"] == 4 and metrics["normal_false_alarm_count"] == 2
    assert metrics["duplicate_alarm_count"] == 1 and metrics["late_only_event_count"] == 1
    assert metrics["deadline_recall"] == 0.5
    assert metrics["deadline_precision"] == pytest.approx(0.2)
    assert metrics["deadline_f1"] == pytest.approx(2 / 7)
    assert metrics["sequence_fpr"] == 0.5
    assert metrics["normal_observation_hours"] == pytest.approx(0.1 / 3600)
    assert metrics["far_per_24h"] == pytest.approx(2 / (0.1 / 3600) * 24)
    assert metrics["deadline_margin_seconds_median"] == pytest.approx(0.005)
    # Bootstrap F1 = 2TP / (2TP + FP + FN) agrees.
    stats = bootstrap.shot_statistics(unrolled, 0.5, 0.040)
    assert bootstrap.point_metrics(stats)["f1"] == pytest.approx(2 / 7)
    assert bootstrap.point_metrics(stats)["far_per_24h"] == pytest.approx(metrics["far_per_24h"])


def test_reported_f1_convention():
    unrolled = {"n": item([0.9] * 5, 0), "d": item([0.1] * 20, 1)}
    metrics = policy.fixed_policy_metrics(unrolled, 0.5)
    assert math.isnan(metrics["deadline_f1"])
    assert policy.reported_f1(metrics) == 0.0
    assert policy.selection_metrics(metrics)["deadline_f1"] == 0.0


def test_deadline_scores():
    unrolled = {
        "n": item([0.2, 0.7, 0.3], 0),
        "d": item([0.1, 0.4, 0.3, 0.9, 0.95, 0.99, 0.99, 0.99, 0.99, 0.99], 1),  # deadline index 1
        "late": item([0.9, 0.9, 0.9], 1),  # no landmark with 40 ms remaining
    }
    table = ranking.deadline_score_table(unrolled, 0.040)
    np.testing.assert_allclose(table["scores"], [0.7, 0.4, ranking.NO_ALARM_SCORE])
    assert table["n_disruptive_without_valid_landmark"] == 1
    labels, scores = ranking.deadline_shot_scores(unrolled)
    assert labels.tolist() == [0, 1, 1]
    assert ranking.deadline_auroc(unrolled) == 0.0
    # min_consecutive = 2: largest window minimum ending at an eligible index.
    two = ranking.max_alarm_threshold_score([0.1, 0.8, 0.6, 0.9], None, {"min_consecutive": 2})
    assert two == 0.6


def test_calibration_objective_and_fallback():
    unrolled = make_unrolled(30, 15, seed=4)
    sequences = deadlines.event_sequences(unrolled)
    thresholds = policy.threshold_candidates(sequences)
    candidates = policy.ThresholdIndex(sequences).metrics(thresholds)
    fars = sorted({c["far_per_24h"] for c in candidates})
    limits = {"tight": fars[1], "loose": fars[len(fars) // 2]}
    result = policy.calibrate(unrolled, limits)
    for name, limit in limits.items():
        point = result["operating_points"][name]
        assert point["threshold"] in thresholds
        feasible = [c for c in candidates if c["far_per_24h"] <= limit]
        assert point["calibration_metrics"]["far_per_24h"] <= limit
        assert point["calibration_metrics"]["deadline_recall"] == max(c["deadline_recall"] for c in feasible)
    # Infeasible budget (a normal shot saturates at 1.0): keep the minimum-FAR candidate.
    saturated = {**unrolled, "n_sat": item([1.0] * 50, 0)}
    point = policy.calibrate(saturated, {"zero": 0.0})["operating_points"]["zero"]
    assert not point["far_constraint_satisfied"]
    sequences = deadlines.event_sequences(saturated)
    candidates = policy.ThresholdIndex(sequences).metrics(policy.threshold_candidates(sequences))
    lowest = min(c["far_per_24h"] for c in candidates)
    assert point["calibration_metrics"]["far_per_24h"] == pytest.approx(lowest)
    assert point["calibration_metrics"]["deadline_recall"] == max(
        c["deadline_recall"] for c in candidates if c["far_per_24h"] == lowest)
    assert far_limits("CMOD") == FAR_LIMITS["cmod"]


def test_recall_far_curve_and_resampling():
    unrolled = make_unrolled(30, 15, seed=6)
    curve = curves.recall_far_curve(unrolled)
    points = curve["curve"]
    assert points[0]["deadline_recall"] == 0.0 and points[0]["far_per_24h"] == 0.0  # no-alarm sentinel
    # Each exact state equals a direct evaluation at its threshold.
    for point in points[:: max(1, len(points) // 15)]:
        direct = policy.selection_metrics(policy.fixed_policy_metrics(unrolled, point["threshold"]))
        assert point["deadline_recall"] == direct["deadline_recall"]
        assert point["far_per_24h"] == pytest.approx(direct["far_per_24h"])
    resampled = curves.resample_far_curve(curve)
    assert len(resampled["recall"]) == 200
    assert np.all(np.diff(resampled["recall"]) >= 0)
    toy = [{"far_per_24h": 0.0, "deadline_recall": 0.1}, {"far_per_24h": 10.0, "deadline_recall": 0.5},
           {"far_per_24h": 5.0, "deadline_recall": 0.7}]
    assert curves.resample_far_curve(toy, [1.0, 5.0, 20.0])["recall"] == [0.1, 0.7, 0.7]
    mean = curves.average_resampled_curves([resampled, resampled])
    assert mean["mean"] == resampled["recall"]


def test_paired_bootstrap_properties():
    base = make_unrolled(30, 12, seed=7)
    stats = {s: bootstrap.shot_statistics(perturb(base, 0.05, s), 0.6) for s in range(3)}
    other = {s: bootstrap.shot_statistics(perturb(base, 0.2, 10 + s), 0.6) for s in range(3)}
    functions = bootstrap.bootstrap_metric_functions(("deadline_auprc", "f1"))
    first = bootstrap.paired_bootstrap({"A": stats, "B": other}, functions, B=30)
    second = bootstrap.paired_bootstrap({"A": stats, "B": other}, functions, B=30)
    assert first == second
    assert first["n_disruptive_per_replicate"] == 12 and first["n_normal_per_replicate"] == 30
    same = bootstrap.paired_bootstrap({"A": stats, "B": stats}, functions, B=30)
    for difference in same["differences"]:
        assert difference["estimate"] == 0.0 and difference["ci95"] == [0.0, 0.0]
    estimate = first["method_metrics"]["A"]["deadline_auprc"]["estimate"]
    assert estimate == pytest.approx(np.mean([bootstrap.point_metrics(stats[s])["deadline_auprc"] for s in range(3)]))
    with pytest.raises(ValueError):
        bootstrap.paired_bootstrap({"A": stats, "B": {0: other[0]}}, functions, B=5)


def test_calibration_bootstrap_shape():
    calibration = make_unrolled(30, 15, seed=8)
    test = make_unrolled(30, 15, seed=9, id_offset=5000)
    result = bootstrap.calibration_bootstrap(calibration, test, 15000.0, B=6, fractions=(1.0,))
    summary = result["calibration_sizes"]["1.0"]["summaries"]
    assert set(summary) == {"threshold", "deadline_recall", "deadline_precision", "deadline_f1", "far_per_24h"}
    assert len(result["calibration_sizes"]["1.0"]["samples"]) == 6
    table = bootstrap.calibration_summary([result, result])
    assert table["median"] == summary["deadline_f1"]["median"]


def test_configuration_from_config():
    config = {"seed": 0, "optimizer": {"lr": 1e-4}, "model": {"survival": {"horizon_seconds": 0.08, "dsm": {"k": 3}}},
              "train": {"tls": {"survtls_time_step_seconds": 0.005}}}
    assert selection.configuration_from_config(config) == {
        "horizon_ms": 80.0, "k": 3, "learning_rate": 1e-4, "survtls_time_step_seconds": 0.005}
    assert selection.configuration_from_config({"horizon_ms": 40})["horizon_ms"] == 40.0
    survtls = {"method": "survtls", "target": {"horizon": 0.08, "t_max": 0.24, "time_step": None},
               "train": {"lr": 1e-4}, "seed": 0,
               "resolved_target": {"h_true": 0.08, "t_max": 0.24, "time_step": 0.005}}
    assert selection.configuration_from_config(survtls) == {
        "horizon_ms": 80.0, "k": None, "learning_rate": 1e-4, "survtls_time_step_seconds": 0.005}
    rows = [{"run_dir": "b", "horizon_ms": 80, "monitor_deadline_f1": 0.5, "monitor_recall": 0.4,
             "monitor_precision": 0.3, "monitor_far_per_24h": 100.0},
            {"run_dir": "a", "horizon_ms": 40, "monitor_deadline_f1": 0.5, "monitor_recall": 0.4,
             "monitor_precision": 0.3, "monitor_far_per_24h": 100.0},
            {"run_dir": "c", "horizon_ms": 20, "monitor_deadline_f1": None, "monitor_recall": 0.9,
             "monitor_precision": 0.9, "monitor_far_per_24h": 1.0}]
    assert selection.select_configuration(rows)["selected"]["run_dir"] == "a"  # shorter horizon
