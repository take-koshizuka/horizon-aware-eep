"""Paired shot-bootstrap comparison of two methods over their training seeds.

Usage::

    python -m heep.evaluation.compare --machine d3d \\
        --left runs/d3d/tls/<tag>/seed* --right runs/d3d/rf/<tag>/seed* \\
        --left-name TLS --right-name RF

For each run the frozen middle-budget threshold is read from ``metrics.json``
(written by :mod:`heep.evaluation.evaluate_run`) or recalibrated on the
calibration split; test shots are then reduced to per-shot statistics and the
paired, label-stratified bootstrap (``B = 2000``, seed ``20261007``) reports
left-minus-right differences of Deadline AUPRC and Deadline F1 (by default)
with 95 % percentile intervals. Both sides must have the same training seeds.
Port of the comparison step of ``scripts/paper_revision/followup_recompute.py``
and ``tls_interval_followup_report.py``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from heep.evaluation.bootstrap import (
    PAPER_COMPARISON_METRICS,
    bootstrap_metric_functions,
    paired_bootstrap,
    point_metrics,
    shot_statistics,
)
from heep.evaluation.files import jsonable, load_predictions, read_config, read_json, run_seed, write_json
from heep.evaluation.policy import calibrate
from heep.evaluation.protocol import (
    BOOTSTRAP_B,
    BOOTSTRAP_SEED,
    DEADLINE_SECONDS,
    PAPER_ALARM_CONFIG,
    PRIMARY_BUDGET,
    far_limits,
)


def frozen_policy(run_dir, machine, budget=PRIMARY_BUDGET, w=DEADLINE_SECONDS):
    """``(threshold, alarm_config)`` of a run's validation-calibrated policy."""
    run_dir = Path(run_dir)
    path = run_dir / "metrics.json"
    if path.is_file():
        metrics = read_json(path)
        if metrics.get("machine") not in (None, machine):
            raise ValueError(f"{path} was computed for {metrics.get('machine')}, not {machine}")
        point = metrics["operating_points"][budget]
        return float(point["threshold"]), point["alarm_config"]
    calibration = load_predictions(run_dir / "predictions" / "calibration.pkl")
    limits = far_limits(machine)
    point = calibrate(calibration, {budget: limits[budget]}, w, PAPER_ALARM_CONFIG)["operating_points"][budget]
    return float(point["threshold"]), point["alarm_config"]


def run_statistics(run_dirs, machine, budget=PRIMARY_BUDGET, w=DEADLINE_SECONDS) -> dict:
    """``{training_seed: shot_statistics}`` for the runs of one method."""
    output = {}
    for run_dir in run_dirs:
        run_dir = Path(run_dir)
        seed = run_seed(run_dir, read_config(run_dir))
        if seed is None:
            raise ValueError(f"cannot determine the training seed of {run_dir}")
        if seed in output:
            raise ValueError(f"duplicate training seed {seed} among {run_dirs}")
        threshold, alarm_config = frozen_policy(run_dir, machine, budget, w)
        test = load_predictions(run_dir / "predictions" / "test.pkl")
        output[seed] = shot_statistics(test, threshold, w, alarm_config)
    return output


def compare(left_dirs, right_dirs, machine, *, left_name="left", right_name="right",
            metrics=PAPER_COMPARISON_METRICS, B=BOOTSTRAP_B, seed=BOOTSTRAP_SEED,
            budget=PRIMARY_BUDGET, w=DEADLINE_SECONDS) -> dict:
    if left_name == right_name:
        raise ValueError("left and right names must differ")
    runs = {left_name: run_statistics(left_dirs, machine, budget, w),
            right_name: run_statistics(right_dirs, machine, budget, w)}
    functions = bootstrap_metric_functions(metrics)
    result = paired_bootstrap(runs, functions, B=B, seed=seed, pairs=[(left_name, right_name)])
    per_seed = {name: {str(s): point_metrics(data, functions) for s, data in sorted(by_seed.items())}
                for name, by_seed in runs.items()}
    return {"machine": machine, "w": float(w), "budget": budget,
            "runs": {left_name: [str(p) for p in left_dirs], right_name: [str(p) for p in right_dirs]},
            "per_seed_own_shots": per_seed, **result}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--left", nargs="+", required=True, type=Path, help="run directories (one per seed)")
    parser.add_argument("--right", nargs="+", required=True, type=Path, help="run directories (one per seed)")
    parser.add_argument("--machine", required=True, choices=("d3d", "cmod", "east"))
    parser.add_argument("--left-name", default="left")
    parser.add_argument("--right-name", default="right")
    parser.add_argument("--metrics", default=",".join(PAPER_COMPARISON_METRICS),
                        help="comma-separated bootstrap metrics (default: deadline_auprc,f1)")
    parser.add_argument("--B", type=int, default=BOOTSTRAP_B)
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    parser.add_argument("--output", type=Path, help="optional JSON output path")
    args = parser.parse_args(argv)
    result = compare(args.left, args.right, args.machine, left_name=args.left_name,
                     right_name=args.right_name, metrics=tuple(m for m in args.metrics.split(",") if m),
                     B=args.B, seed=args.seed)
    if args.output:
        write_json(args.output, result)
    summary = [{key: d[key] for key in ("left", "right", "metric", "estimate", "ci95", "p_diff_le_zero")}
               for d in result["differences"]]
    print(json.dumps(jsonable({"n_common_shots": result["n_common_shots"],
                               "training_seeds": result["training_seeds"], "differences": summary}), indent=2))


if __name__ == "__main__":
    main()
