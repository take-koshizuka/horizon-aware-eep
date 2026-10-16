"""Select a configuration on the monitor split from seed-0 runs.

Usage::

    python -m heep.evaluation.select --runs 'runs/d3d/tls/*/seed0' --machine d3d

Each run is calibrated on its calibration split and evaluated on its monitor
split (``metrics.json`` from :mod:`heep.evaluation.evaluate_run` is reused when
present). The configuration with the highest monitor Deadline F1 at the middle
FAR budget wins; see :mod:`heep.evaluation.selection` for the tie-breaks. Runs
whose training seed is not 0 are ignored. Test predictions are never read.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

from heep.evaluation.evaluate_run import operating_points
from heep.evaluation.files import jsonable, load_run_predictions, read_config, read_json, run_seed, write_json
from heep.evaluation.protocol import SELECTION_SEED
from heep.evaluation.selection import candidate_row, configuration_from_config, select_configuration


def _expand(patterns):
    paths = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern)) if any(c in pattern for c in "*?[") else [pattern]
        paths.extend(Path(p) for p in matches)
    return list(dict.fromkeys(paths))


def candidate_for_run(run_dir, machine, recompute=False) -> dict:
    """Selection row of one run (monitor metrics at the middle budget)."""
    run_dir = Path(run_dir)
    config = read_config(run_dir)
    configuration = configuration_from_config(config)
    metrics_path = run_dir / "metrics.json"
    if metrics_path.is_file() and not recompute:
        metrics = read_json(metrics_path)
        if metrics.get("machine") not in (None, machine):
            raise ValueError(f"{metrics_path} was computed for {metrics.get('machine')}, not {machine}")
    else:
        metrics = operating_points(load_run_predictions(run_dir, ("calibration", "monitor")), machine)
    return candidate_row(run_dir, metrics, configuration)


def select_runs(patterns, machine, recompute=False) -> dict:
    rows, skipped = [], []
    for run_dir in _expand(patterns):
        seed = run_seed(run_dir)
        if seed is not None and seed != SELECTION_SEED:
            skipped.append({"run_dir": str(run_dir), "reason": f"training seed {seed} != {SELECTION_SEED}"})
            continue
        rows.append(candidate_for_run(run_dir, machine, recompute))
    result = select_configuration(rows)
    return {"machine": machine, "selection_seed": SELECTION_SEED, **result, "skipped": skipped}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runs", nargs="+", required=True, help="run directories or glob patterns")
    parser.add_argument("--machine", required=True, choices=("d3d", "cmod", "east"))
    parser.add_argument("--output", type=Path, help="optional JSON output path")
    parser.add_argument("--recompute", action="store_true", help="ignore existing metrics.json files")
    args = parser.parse_args(argv)
    result = select_runs(args.runs, args.machine, args.recompute)
    if args.output:
        write_json(args.output, result)
    for row in result["ranking"]:
        print(f"  F1={row['monitor_deadline_f1']} recall={row['monitor_recall']} "
              f"precision={row['monitor_precision']} FAR={row['monitor_far_per_24h']} "
              f"H={row['horizon_ms']} K={row['k']} lr={row['learning_rate']}  {row['run_dir']}",
              file=sys.stderr)
    print(json.dumps(jsonable({"selected": result["selected"], "skipped": result["skipped"]}), indent=2))


if __name__ == "__main__":
    main()
