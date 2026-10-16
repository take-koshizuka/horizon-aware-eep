"""End-to-end tests of the evaluation command-line tools on synthetic run directories."""

from __future__ import annotations

import json

import pytest

from heep.evaluation import compare, evaluate_run, select
from heep.evaluation.files import read_json
from heep.evaluation.synthetic import make_unrolled, perturb, write_run

SHOTS = {"n_normal": 120, "n_disruptive": 40, "min_length": 150, "max_length": 700}


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("runs")
    base = {split: make_unrolled(seed=i, id_offset=10000 * i, **SHOTS)
            for i, split in enumerate(("calibration", "monitor", "test"))}
    dirs = {}
    counter = 0
    for method, scale in (("tls", 0.03), ("rf", 0.12)):
        for tag, horizon in (("h40", 0.04), ("h80", 0.08)):
            for seed in (0, 1, 2):
                predictions = {}
                for split, values in base.items():
                    counter += 1
                    predictions[split] = perturb(values, scale, seed=counter)
                config = {"seed": seed, "model": {"horizon_seconds": horizon}, "optimizer": {"lr": 1e-3}}
                dirs[method, tag, seed] = write_run(root / "cmod" / method / tag / f"seed{seed}", predictions, config)
    return root, dirs


def test_evaluate_run_cli(runs, capsys):
    _, dirs = runs
    run_dir = dirs["tls", "h40", 0]
    evaluate_run.main(["--run-dir", str(run_dir), "--machine", "cmod", "--calibration-bootstrap", "3"])
    metrics = read_json(run_dir / "metrics.json")
    assert set(metrics["operating_points"]) == {"low", "middle", "high"}
    middle = metrics["operating_points"]["middle"]
    assert middle["far_limit"] == 1300.0
    assert set(middle) >= {"threshold", "calibration", "monitor", "test", "alarm_config"}
    assert metrics["seed"] == 0 and metrics["configuration"]["horizon_ms"] == 40.0
    assert set(metrics["multi_deadline"]) == {"0.010", "0.040", "0.100", "0.300"}
    assert metrics["ranking"]["test"]["auroc"] == metrics["multi_deadline"]["0.040"]["ranking"]["auroc"]
    assert len(metrics["recall_far"]["resampled"]["recall"]) == 200
    assert "AUC_zhu" in metrics["disruptionbench"]["metrics"]
    assert "calibration_bootstrap" in metrics
    # Calibration thresholds respect the budget ordering.
    thresholds = [metrics["operating_points"][name]["threshold"] for name in ("low", "middle", "high")]
    assert thresholds[0] >= thresholds[1] >= thresholds[2]
    assert "test deadline AUROC" in capsys.readouterr().out


def test_select_cli(runs, tmp_path, capsys):
    root, dirs = runs
    output = tmp_path / "selection.json"
    select.main(["--runs", str(root / "cmod" / "tls" / "*" / "seed*"), "--machine", "cmod",
                 "--output", str(output)])
    result = read_json(output)
    assert len(result["ranking"]) == 2  # seed0 of h40 and h80
    assert len(result["skipped"]) == 4  # seeds 1 and 2
    assert result["selected"]["run_dir"] in {str(dirs["tls", "h40", 0]), str(dirs["tls", "h80", 0])}
    printed = json.loads(capsys.readouterr().out)
    assert printed["selected"]["run_dir"] == result["selected"]["run_dir"]


def test_compare_cli(runs, tmp_path, capsys):
    _, dirs = runs
    output = tmp_path / "compare.json"
    left = [str(dirs["tls", "h40", s]) for s in (0, 1, 2)]
    right = [str(dirs["rf", "h40", s]) for s in (0, 1, 2)]
    compare.main(["--machine", "cmod", "--left", *left, "--right", *right, "--left-name", "TLS",
                  "--right-name", "RF", "--B", "20", "--output", str(output)])
    result = read_json(output)
    assert result["training_seeds"] == [0, 1, 2]
    assert [(d["left"], d["right"], d["metric"]) for d in result["differences"]] == [
        ("TLS", "RF", "deadline_auprc"), ("TLS", "RF", "f1")]
    for difference in result["differences"]:
        low, high = difference["ci95"]
        assert low <= high
    assert set(result["per_seed_own_shots"]["TLS"]) == {"0", "1", "2"}
    assert json.loads(capsys.readouterr().out)["n_common_shots"] == 160
