"""CCNN training CLI (heep.training.train_ccnn): config layering and a 1-epoch smoke run."""

import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from heep.data.dataset import ShotDataset, fit_scaler
from heep.data.splits import split_shots
from heep.data.synthetic import make_synthetic_records
from heep.evaluation.ranking import deadline_auroc
from heep.models.ccnn import CCNNClassifier, prefix_final_probabilities
from heep.training.train_ccnn import load_config, load_model, sanity_forward

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs" / "ccnn.yaml"


def test_load_config_layers():
    selected = {"cmod": 0.020, "d3d": 0.120, "east": 0.120}
    for machine, horizon in selected.items():
        assert load_config(CONFIG, machine)["target"]["horizon"] == horizon
    config = load_config(CONFIG, "d3d", ["train.epochs=3", "network.hidden_channels=4"], horizon_ms=40)
    assert config["target"]["horizon"] == pytest.approx(0.040)
    assert config["train"]["epochs"] == 3 and config["network"]["hidden_channels"] == 4
    assert config["train"]["lr"] == 1.0e-3 and config["train"]["batch_size"] == 50
    assert config["inference"] == {"min_prefix_length": 15, "prefix_batch_size": 128}
    assert config["machine"] == "d3d" and "machines" not in config
    with pytest.raises(ValueError):
        load_config(None, "d3d")  # no horizon anywhere
    with pytest.raises(ValueError):
        load_config(CONFIG, "d3d", ["target.h_min=0.04"])


def test_sanity_forward_fixes_kernel_length_and_isolates_rng():
    records = make_synthetic_records(30, 3, min_len=40, max_len=120, seed=1)
    keys = sorted(records)
    dataset = ShotDataset(records, keys, fit_scaler(records, keys), t_useful=0.040)
    torch.manual_seed(0)
    model = CCNNClassifier(3)
    model.train()
    state = torch.get_rng_state()
    length = sanity_forward(model, dataset, batch_size=4, device="cpu")
    assert torch.equal(torch.get_rng_state(), state)
    assert model.training
    assert length == max(dataset.lengths[:4]) == model.network.kernel_train_length
    assert all(bool(conv.initialized[0]) for conv in model.network.flex_convs())


def test_cli_one_epoch_smoke(tmp_path):
    records = make_synthetic_records(40, 4, min_len=40, max_len=160, seed=3)
    data_dir = tmp_path / "data"
    (data_dir / "d3d").mkdir(parents=True)
    with (data_dir / "d3d" / "records.pkl").open("wb") as handle:
        pickle.dump(records, handle)
    out = tmp_path / "runs" / "d3d" / "ccnn" / "h40" / "seed0"
    command = [sys.executable, "-m", "heep.training.train_ccnn", "--config", str(CONFIG), "--machine", "d3d",
               "--seed", "0", "--data-dir", str(data_dir), "--out", str(out), "--horizon-ms", "40",
               "--device", "cpu", "--set", "train.epochs=1", "--set", "train.batch_size=8"]
    completed = subprocess.run(command, cwd=REPO, capture_output=True, text=True, timeout=600)
    assert completed.returncode == 0, completed.stderr[-3000:]

    for name in ("config.yaml", "checkpoint.pt", "train_log.jsonl"):
        assert (out / name).is_file(), name
    config = yaml.safe_load((out / "config.yaml").read_text())
    assert config["method"] == "ccnn" and config["seed"] == 0
    assert config["target"]["horizon"] == pytest.approx(0.040)
    kernel_length = config["resolved"]["kernel_train_length"]
    assert config["resolved"]["training_protocol"] == "positive_training_prefix_cutoff_at_H"

    lines = [json.loads(line) for line in (out / "train_log.jsonl").read_text().splitlines()]
    assert lines[0]["event"] == "start" and lines[-1]["event"] == "end"
    epochs = [line for line in lines if "epoch" in line]
    assert len(epochs) == 1 and "monitor/deadline_auroc" in epochs[0]
    assert lines[-1]["stop_reason"] == "max_epochs" and lines[-1]["best_epoch"] == 0

    checkpoint = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert checkpoint["method"] == "ccnn" and checkpoint["kernel_train_length"] == kernel_length
    model = load_model(out)
    assert model.network.kernel_train_length == kernel_length

    splits = split_shots(records)
    scaler40 = fit_scaler(records, splits["train"], t_useful=0.040)
    for split in ("calibration", "monitor", "test"):
        with (out / "predictions" / f"{split}.pkl").open("rb") as handle:
            unrolled = pickle.load(handle)
        dataset = ShotDataset(records, splits[split], scaler40, t_useful=0.040)
        assert set(unrolled) == {str(records[key]["shot_id"]) for key in dataset.keys}
        for item in unrolled.values():
            proba = np.asarray(item["proba_shot"])
            assert proba.shape == np.asarray(item["time_shot"]).shape == np.asarray(item["time_until_disrupt"]).shape
            assert np.all(proba[:14] == 0) and np.all((proba >= 0) & (proba <= 1))
            assert item["label_shot"] in (0, 1)
            if item["label_shot"] == 0:
                assert np.isinf(item["warning_time_until_disrupt"]).all()
        if split == "test":
            index = 0
            x = dataset[index]["x"]
            expected = prefix_final_probabilities(model.network, x)
            got = unrolled[str(records[dataset.keys[index]]["shot_id"])]["proba_shot"]
            np.testing.assert_allclose(got, expected, rtol=0, atol=1e-7)
        score = deadline_auroc(unrolled, w=0.040)
        assert np.isnan(score) or 0.0 <= score <= 1.0
