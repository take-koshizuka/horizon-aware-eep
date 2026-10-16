"""Smoke test of ``python -m heep.training.train_survival`` on tiny synthetic data."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch

from heep.data.synthetic import make_synthetic_records
from heep.training import train_survival

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("method", ["dsm", "dcph"])
def test_cli_writes_run_directory(tmp_path, method):
    data_dir = tmp_path / "data" / "d3d"
    data_dir.mkdir(parents=True)
    with (data_dir / "records.pkl").open("wb") as handle:
        pickle.dump(make_synthetic_records(n_shots=40, n_channels=3, seed=5), handle)
    out = tmp_path / "run"
    train_survival.main([
        "--config", str(ROOT / "configs" / f"{method}.yaml"), "--machine", "d3d", "--seed", "0",
        "--data-dir", str(tmp_path / "data"), "--out", str(out), "--device", "cpu",
        "--set", "train.epochs=2", "--set", "train.batch_size=8", "--set", "pretrain.iters=50",
        "--set", "encoder.hidden_dim=8", "--set", "encoder.mlp_hidden_dim=8",
    ] + (["--set", "model.k=1"] if method == "dsm" else []))

    for name in ("config.yaml", "checkpoint.pt", "train_log.jsonl"):
        assert (out / name).is_file()
    lines = [json.loads(line) for line in (out / "train_log.jsonl").read_text().splitlines()]
    assert lines[0]["event"] == "start" and lines[-1]["event"] == "end"
    test = pickle.load((out / "predictions" / "test.pkl").open("rb"))
    for split in ("calibration", "monitor"):
        assert (out / "predictions" / f"{split}.pkl").is_file()
    for item in test.values():
        assert set(item) >= {"proba_shot", "time_shot", "time_until_disrupt", "warning_time_until_disrupt",
                             "label_shot"}
        assert item["proba_shot"].shape == item["time_shot"].shape
        assert np.all((item["proba_shot"] >= 0) & (item["proba_shot"] <= 1))
        if item["label_shot"] == 0:
            assert np.all(np.isinf(item["time_until_disrupt"]))

    # Reloading the checkpoint reproduces the written scores.
    model, baseline, checkpoint = train_survival.load_checkpoint(out / "checkpoint.pt")
    assert checkpoint["method"] == method and (baseline is not None) == (method == "dcph")
    records = pickle.load((data_dir / "records.pkl").open("rb"))
    from heep.data.splits import split_shots
    splits = split_shots(records, machine="d3d")
    paths = train_survival.write_survival_predictions(model, method, records, splits, tmp_path / "again",
                                                      horizon=checkpoint["horizon"], baseline=baseline)
    again = pickle.load(paths["test"].open("rb"))
    for key, item in test.items():
        np.testing.assert_array_equal(again[key]["proba_shot"], item["proba_shot"])
    assert torch.get_default_dtype() == torch.float32
