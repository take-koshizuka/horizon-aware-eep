"""End-to-end smoke test of ``python -m heep.training.train`` on synthetic records."""

import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from heep.data.synthetic import make_synthetic_records
from heep.models.eep import build_network
from heep.training.train import main

ROOT = Path(__file__).resolve().parents[1]
FAST = ["--set", "train.epochs=2", "--set", "train.warmup_epochs=1", "--set", "train.batch_size=8"]
# The synthetic data are too small for the paper's 120 ms cohort; use 40 ms.
SMALL_COHORT = {"hard_eep": ["--set", "target.cohort_horizon=0.040"],
                "tls": ["--set", "target.cohort_horizon=0.040"], "survtls": []}


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("prepared")
    (root / "d3d").mkdir()
    records = make_synthetic_records(30, 3, min_len=20, max_len=250, seed=5)
    with (root / "d3d" / "records.pkl").open("wb") as handle:
        pickle.dump(records, handle)
    return root


def _check_run(run_dir, records):
    assert (run_dir / "config.yaml").is_file()
    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    log = [json.loads(line) for line in (run_dir / "train_log.jsonl").read_text().splitlines()]
    assert log[0]["event"] == "start" and log[-1]["event"] == "end"
    assert sum(1 for entry in log if "monitor/deadline_auroc" in entry) == 2

    checkpoint = torch.load(run_dir / "checkpoint.pt", weights_only=False)
    model = build_network(checkpoint["method"], checkpoint["input_dim"], checkpoint["encoder"],
                          checkpoint["target"])
    model.load_state_dict(checkpoint["state_dict"])

    by_id = {str(r["shot_id"]): r for r in records.values()}
    seen = set()
    for split in ("calibration", "monitor", "test"):
        unrolled = pickle.loads((run_dir / "predictions" / f"{split}.pkl").read_bytes())
        assert unrolled and not (set(unrolled) & seen)
        seen |= set(unrolled)
        for shot_id, item in unrolled.items():
            record = by_id[shot_id]
            n = len(record["data"])
            assert set(item) >= {"proba_shot", "time_shot", "time_until_disrupt",
                                 "warning_time_until_disrupt", "label_shot"}
            for key in ("proba_shot", "time_shot", "time_until_disrupt", "warning_time_until_disrupt"):
                assert item[key].shape == (n,) and item[key].dtype == np.float64
            assert np.all((item["proba_shot"] >= 0) & (item["proba_shot"] <= 1))
            assert item["label_shot"] == record["label"]
            np.testing.assert_array_equal(item["time_shot"], record["time"].astype(float))
            if record["label"] == 0:
                assert np.isinf(item["warning_time_until_disrupt"]).all()
            else:
                np.testing.assert_array_equal(item["warning_time_until_disrupt"],
                                              record["time_until_disrupt"].astype(float))
    return config


@pytest.mark.parametrize("method", ["hard_eep", "tls", "survtls"])
def test_train_cli_writes_run_directory(method, data_dir, tmp_path):
    records = pickle.loads((data_dir / "d3d" / "records.pkl").read_bytes())
    out = tmp_path / method
    main(["--config", str(ROOT / "configs" / f"{method}.yaml"), "--machine", "d3d", "--seed", "0",
          "--data-dir", str(data_dir), "--out", str(out), "--device", "cpu", *FAST,
          *SMALL_COHORT[method]])
    config = _check_run(out, records)
    assert config["method"] == method and config["train"]["epochs"] == 2


def test_training_is_deterministic(data_dir, tmp_path):
    outputs = []
    for name in ("a", "b"):
        out = tmp_path / name
        main(["--config", str(ROOT / "configs" / "tls.yaml"), "--machine", "d3d", "--seed", "3",
              "--data-dir", str(data_dir), "--out", str(out), "--device", "cpu", *FAST])
        outputs.append(pickle.loads((out / "predictions" / "test.pkl").read_bytes()))
    for shot_id, item in outputs[0].items():
        np.testing.assert_array_equal(item["proba_shot"], outputs[1][shot_id]["proba_shot"])


def test_module_entry_point(data_dir, tmp_path):
    out = tmp_path / "cli"
    result = subprocess.run(
        [sys.executable, "-m", "heep.training.train", "--config", str(ROOT / "configs" / "survtls.yaml"),
         "--machine", "d3d", "--seed", "1", "--data-dir", str(data_dir), "--out", str(out),
         "--device", "cpu", *FAST, "--set", "target.time_step=null", "--set", "encoder.encoder=mlp"],
        cwd=ROOT, capture_output=True, text=True, timeout=600,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    config = yaml.safe_load((out / "config.yaml").read_text())
    assert config["resolved_target"]["time_step"] == pytest.approx(0.005)  # 1 / 200 Hz
    assert all((out / "predictions" / f"{s}.pkl").is_file() for s in ("calibration", "monitor", "test"))
