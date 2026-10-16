"""Evaluate one run directory from its saved score sequences.

Usage::

    python -m heep.evaluation.evaluate_run --run-dir runs/d3d/tls/<tag>/seed0 --machine d3d

Reads ``predictions/{calibration,monitor,test}.pkl``, calibrates one threshold
per FAR budget on the calibration split, applies each frozen policy to the
monitor and test splits, and adds the test ranking metrics (Deadline AUROC /
AUPRC, recall at normal-shot FPR, partial AUROC) at several deadlines, the
test Recall-FAR curve, warning times, the DisruptionBench metrics at the middle
budget and optionally the calibration bootstrap. Writes ``metrics.json``.

This replaces the calibration and evaluation entry points of the research
repository (``scripts/calibrate_fusiondp_threshold.py``,
``scripts/evaluate_fusiondp_disruptionbench.py``,
``scripts/paper_revision/compute_posthoc_metrics.py``,
``scripts/paper_revision/multi_deadline_alarm_eval.py``,
``scripts/paper_revision/threshold_stability.py``) for saved predictions; model
inference is done by the training code.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from heep.evaluation.alarms import normalize_alarm_config
from heep.evaluation.bootstrap import calibration_bootstrap
from heep.evaluation.curves import (
    multi_deadline_policy,
    multi_deadline_ranking,
    recall_at_far,
    recall_far_curve,
    resample_far_curve,
)
from heep.evaluation.disruptionbench import disruptionbench_metrics
from heep.evaluation.files import load_run_predictions, read_config, run_seed, write_json
from heep.evaluation.policy import (
    calibrate,
    fixed_policy_metrics,
    reported_f1,
    selection_metrics,
    warning_time_distribution,
)
from heep.evaluation.protocol import (
    DEADLINE_SECONDS,
    MULTI_DEADLINES,
    PAPER_ALARM_CONFIG,
    PRIMARY_BUDGET,
    far_limits,
)
from heep.evaluation.ranking import deadline_ranking_metrics, partial_auroc, recall_at_normal_fpr
from heep.evaluation.selection import configuration_from_config


def operating_points(predictions, machine, w=DEADLINE_SECONDS, alarm_config=None) -> dict:
    """Calibrate on ``calibration`` and evaluate each frozen policy on monitor/test.

    ``predictions`` maps split names to unrolled predictions; ``test`` is optional.
    """
    config = normalize_alarm_config(PAPER_ALARM_CONFIG if alarm_config is None else alarm_config)
    calibration = calibrate(predictions["calibration"], far_limits(machine), w, config)
    points = {}
    for name, point in calibration["operating_points"].items():
        threshold = point["threshold"]
        entry = {key: point[key] for key in ("far_limit", "far_constraint", "far_constraint_satisfied",
                                             "threshold", "alarm_config")}
        entry["calibration"] = point["calibration_metrics"]
        entry["monitor"] = selection_metrics(fixed_policy_metrics(predictions["monitor"], threshold, w, config))
        if "test" in predictions:
            test = fixed_policy_metrics(predictions["test"], threshold, w, config)
            test["deadline_f1_reported"] = reported_f1(test)
            entry["test"] = test
        points[name] = entry
    return {"n_threshold_candidates": calibration["n_threshold_candidates"],
            "configured_thresholds": calibration["configured_thresholds"],
            "max_auto_threshold_candidates": calibration["max_auto_threshold_candidates"],
            "operating_points": points}


def evaluate_predictions(predictions, machine, *, w=DEADLINE_SECONDS, deadlines=MULTI_DEADLINES,
                         alarm_config=None, full_curve=False, calibration_bootstrap_b=0) -> dict:
    """All paper metrics of one run from its calibration, monitor and test predictions."""
    config = normalize_alarm_config(PAPER_ALARM_CONFIG if alarm_config is None else alarm_config)
    limits = far_limits(machine)
    test = predictions["test"]
    policy = operating_points(predictions, machine, w, config)
    middle = policy["operating_points"][PRIMARY_BUDGET]["threshold"]

    curve = recall_far_curve(test, w, config)
    points = curve.pop("curve")
    recall_far = {"w": float(w), "deployable": False,
                  "transition_level_count": curve["transition_level_count"],
                  "normal_observation_hours": curve["normal_observation_hours"],
                  "recall_at_far": recall_at_far(points, limits),
                  "resampled": resample_far_curve(points)}
    if full_curve:
        recall_far["curve"] = points

    output = {
        "machine": machine,
        "deadline_seconds": float(w),
        "alarm_config": config,
        "far_limits": limits,
        "n_shots": {split: len(values) for split, values in predictions.items()},
        "threshold_candidates": {
            "configured": policy["configured_thresholds"],
            "max_auto": policy["max_auto_threshold_candidates"],
            "n": policy["n_threshold_candidates"],
        },
        "operating_points": policy["operating_points"],
        "ranking": {
            "monitor": deadline_ranking_metrics(predictions["monitor"], w, config),
            "test": {**deadline_ranking_metrics(test, w, config),
                     "recall_at_normal_fpr": recall_at_normal_fpr(test, w, alarm_config=config),
                     "partial_auroc": partial_auroc(test, w, alarm_config=config)},
        },
        "multi_deadline": multi_deadline_ranking(test, deadlines, config),
        "multi_deadline_policy": multi_deadline_policy(predictions["calibration"], test, limits,
                                                       deadlines, config),
        "recall_far": recall_far,
        "warning_time": warning_time_distribution(test, middle, w, config),
        "disruptionbench": disruptionbench_metrics(test, middle, w),
    }
    if calibration_bootstrap_b:
        result = calibration_bootstrap(predictions["calibration"], test, limits[PRIMARY_BUDGET], w, config,
                                       B=int(calibration_bootstrap_b))
        for value in result["calibration_sizes"].values():
            value.pop("samples")
        output["calibration_bootstrap"] = result
    return output


def evaluate_run(run_dir, machine, **options) -> dict:
    """Evaluate ``run_dir`` and return the metrics (configuration and seed included)."""
    run_dir = Path(run_dir)
    config = read_config(run_dir)
    result = evaluate_predictions(load_run_predictions(run_dir), machine, **options)
    return {"run_dir": str(run_dir), "seed": run_seed(run_dir, config),
            "configuration": configuration_from_config(config), **result}


def _floats(text):
    return tuple(float(v) for v in str(text).split(",") if v.strip())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--machine", required=True, choices=("d3d", "cmod", "east"))
    parser.add_argument("--deadline", type=float, default=DEADLINE_SECONDS,
                        help="primary warning deadline w in seconds (default 0.040)")
    parser.add_argument("--deadlines", type=_floats, default=MULTI_DEADLINES,
                        help="comma-separated deadlines of the multi-deadline analysis")
    parser.add_argument("--output", type=Path, help="default: <run-dir>/metrics.json")
    parser.add_argument("--full-curve", action="store_true", help="also store every Recall-FAR state")
    parser.add_argument("--calibration-bootstrap", type=int, default=0, metavar="B",
                        help="calibration bootstrap replicates per fraction (paper: 1000; 0 = skip)")
    args = parser.parse_args(argv)

    metrics = evaluate_run(args.run_dir, args.machine, w=args.deadline, deadlines=args.deadlines,
                           full_curve=args.full_curve, calibration_bootstrap_b=args.calibration_bootstrap)
    output = write_json(args.output or args.run_dir / "metrics.json", metrics)
    ranking = metrics["ranking"]["test"]
    print(f"[evaluate] {args.run_dir} ({args.machine}) -> {output}")
    print(f"  test deadline AUROC={ranking['auroc']:.4f} AUPRC={ranking['auprc']:.4f} "
          f"(n={ranking['n']}, disruptive={ranking['n_disruptive']})")
    for name, point in metrics["operating_points"].items():
        test = point["test"]
        print(f"  {name:>6}: threshold={point['threshold']:.6g} test recall={test['deadline_recall']:.4f} "
              f"precision={test['deadline_precision']:.4f} F1={test['deadline_f1_reported']:.4f} "
              f"FAR/24h={test['far_per_24h']:.1f}")


if __name__ == "__main__":
    main()
