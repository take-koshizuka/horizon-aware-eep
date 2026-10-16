"""Regression tests of the CCNN port against the original research code.

The original fusion-dp CCNN (``fusion-dp/models/resnet.py`` + ``fusion-dp/ckconv``),
``fusion-dp/optim.py``, ``scripts/prefix_final_inference.py``,
``scripts/paper_revision/ccnn_protocol.py`` and the DisruptionBench deadline metric are
imported from ``HEEP_ORIGINAL_REPO`` (default ``$HEEP_ORIGINAL_REPO``)
through ``sys.path`` inside this module only; the tests are skipped when it is absent.

Checked: identical initial weights for the same seed, identical outputs and gradients
for the same weights and input (direct and FFT convolution regimes, eval and train mode),
identical optimisation steps, bit-identical prefix-final probabilities, the
``TrainPositiveLeadCutoff`` truncation, the ``PrefixDeadlineAUROC`` monitor value, and
that ``configs/ccnn.yaml`` equals the resolved configs of the paper's CCNN runs.
"""

import glob
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from torch.utils.data import DataLoader

from heep.data.dataset import ShotDataset, collate, fit_scaler
from heep.data.splits import split_shots
from heep.data.synthetic import make_synthetic_records
from heep.models.ccnn import CCNN, CCNNClassifier, prefix_final_probabilities
from heep.training.monitor import monitor_metrics
from heep.training.optim import build_optimizer, stable_clip_grad_norm_
from heep.training.predict import predict_unrolled
from heep.training.train_ccnn import load_config, make_loss_fn

ORIGINAL = Path(os.environ.get("HEEP_ORIGINAL_REPO", "/nonexistent"))
REPO = Path(__file__).resolve().parents[1]

# cfg.net / cfg.kernel / cfg.mask / cfg.conv of every resolved CCNN config of the paper
NET = {"type": "ResNet", "no_hidden": 18, "no_blocks": 2, "no_stages": -1, "data_dim": 1, "data_type": "sequence",
       "dropout": 0.0, "dropout_in": 0.0, "dropout_type": "Dropout1d", "norm": "BatchNorm",
       "nonlinearity": "GELU", "block_width_factors": [0.0], "block": {"type": "S4", "prenorm": True},
       "downsampling": [], "downsampling_size": -1}
KERNEL = {"type": "MAGNet", "no_hidden": 8, "no_layers": 1, "omega_0": 9.54596, "input_scale": 0.0, "bias": True,
          "size": "same", "chang_initialize": True, "norm": "Identity", "nonlinearity": "Identity",
          "init_spatial_value": 1.0, "num_edges": -1, "bottleneck_factor": -1}
MASK = {"type": "gaussian", "init_value": 0.075, "threshold": 0.1, "dynamic_cropping": True,
        "temperature": 0.0, "learn_mean": False}
CONV = {"type": "SeparableFlexConv", "causal": True, "use_fft": True, "bias": True, "padding": "same",
        "stride": 1, "cache": False, "s4": {"mode": "dplr", "init": "fout", "lr": 0.001}}


@pytest.fixture(scope="module")
def original():
    if not (ORIGINAL / "fusion-dp/models/resnet.py").is_file():
        pytest.skip("original research repository not available")
    pytest.importorskip("omegaconf")
    pytest.importorskip("pytorch_lightning")
    # Same order as scripts/train_fusiondp.py: the repository root precedes fusion-dp so that
    # ``models`` is the root package (which extends its path to fusion-dp/models) and other
    # original scripts imported later in the session still find ``models.build_sequence_model``.
    for sub in ("fusion-dp", "", "src", "scripts", "scripts/paper_revision"):
        path = str(ORIGINAL / sub) if sub else str(ORIGINAL)
        if path not in sys.path:
            sys.path.insert(0, path)
    write_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True  # never write into the original repository
    try:
        from omegaconf import OmegaConf
        from models.resnet import ResNet_sequence
        from optim import construct_optimizer
        from prefix_final_inference import build_prefix_final_outputs
        from prefix_final_inference import prefix_final_probabilities as original_prefix_probabilities
        from ccnn_protocol import TrainPositiveLeadCutoff
        from datamodules.lucas_processing import ModelReadyDataset
        from disruptionbench.shot_classification import deadline_ranking_metrics
    finally:
        sys.dont_write_bytecode = write_bytecode

    def network(in_channels):
        return ResNet_sequence(in_channels=in_channels, out_channels=1, net_cfg=OmegaConf.create(NET),
                               kernel_cfg=OmegaConf.create(KERNEL), conv_cfg=OmegaConf.create(CONV),
                               mask_cfg=OmegaConf.create(MASK))

    return types.SimpleNamespace(
        OmegaConf=OmegaConf, network=network, construct_optimizer=construct_optimizer,
        build_prefix_final_outputs=build_prefix_final_outputs,
        prefix_final_probabilities=original_prefix_probabilities,
        TrainPositiveLeadCutoff=TrainPositiveLeadCutoff, ModelReadyDataset=ModelReadyDataset,
        deadline_ranking_metrics=deadline_ranking_metrics,
    )


def _states_equal(a, b):
    return list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a)


def _grads(module):
    return [p.grad.detach().clone() for p in module.parameters()]


# ----------------------------------------------------------------------------- network
@pytest.mark.parametrize("seed,channels", [(0, 5), (7, 13)])
def test_initialisation_matches_original(original, seed, channels):
    torch.manual_seed(seed)
    reference = original.network(channels)
    after_reference = torch.rand(3)
    torch.manual_seed(seed)
    port = CCNN(channels)
    after_port = torch.rand(3)
    assert _states_equal(reference.state_dict(), port.state_dict())
    assert torch.equal(after_reference, after_port)  # same number of RNG draws


@pytest.mark.parametrize("first_length,fft", [(700, True), (60, False)])
def test_outputs_match_original_for_same_weights_and_input(original, first_length, fft):
    channels = 6
    torch.manual_seed(1)
    reference = original.network(channels)
    torch.manual_seed(2)  # different initialisation, then the original weights are loaded
    port = CCNN(channels)
    port.load_state_dict(reference.state_dict())

    # first call (Lightning sanity check: eval, no_grad) fixes the kernel length
    x = torch.randn(4, channels, first_length)
    lengths = [first_length, first_length - 7, 40, 15]
    reference.eval()
    port.eval()
    with torch.no_grad():
        assert torch.equal(reference(x, tuple(lengths)), port(x, torch.tensor(lengths)))
    assert _states_equal(reference.state_dict(), port.state_dict())  # incl. train_length, Chang init
    with torch.no_grad():
        kernel = port.conv1.construct_masked_kernel(x)
    assert (kernel.shape[-1] > 50) == fft

    # training mode: batch-norm statistics, gradients (odd and even padded lengths)
    reference.train()
    port.train()
    for width in (first_length // 2 + 1, first_length // 2):
        x = torch.randn(5, channels, width)
        lengths = (width, width - 3, 31, 17, width - 1)
        out_reference = reference(x, lengths)
        out_port = port(x, torch.tensor(lengths))
        assert torch.equal(out_reference, out_port)
        reference.zero_grad()
        port.zero_grad()
        (out_reference ** 2).sum().backward()
        (out_port ** 2).sum().backward()
        assert all(torch.equal(a, b) for a, b in zip(_grads(reference), _grads(port)))
    assert _states_equal(reference.state_dict(), port.state_dict())

    # prefix-final scores (eval): bit-identical to scripts/prefix_final_inference.py
    reference.eval()
    port.eval()
    shot = torch.randn(300, channels)
    expected = original.prefix_final_probabilities(reference, shot, "cpu", min_prefix_length=15, batch_size=128)
    assert np.array_equal(expected, prefix_final_probabilities(port, shot))
    classifier = CCNNClassifier(channels)
    classifier.network.load_state_dict(reference.state_dict())
    classifier.eval()
    probabilities = torch.sigmoid(classifier.alarm_logits(shot.unsqueeze(0), torch.tensor([300])))[0].numpy()
    np.testing.assert_allclose(probabilities, expected, rtol=0, atol=1e-7)  # <= 1 float32 ulp (sigmoid)
    assert np.array_equal(classifier.alarm_probabilities(shot.unsqueeze(0))[0].numpy(), expected)


def test_training_steps_match_original(original):
    """BCE(pos_weight=1) + AdamW (original param groups) + float64 clipping, three steps."""
    channels = 4
    torch.manual_seed(3)
    reference = original.network(channels)
    torch.manual_seed(3)
    classifier = CCNNClassifier(channels)
    reference.eval()
    classifier.eval()
    with torch.no_grad():
        warm = torch.randn(2, channels, 90)
        reference(warm, (90, 90))
        classifier(warm.transpose(1, 2), torch.tensor([90, 90]))
    optim_cfg = original.OmegaConf.create({"name": "AdamW", "lr": 1e-3, "mask_lr_ratio": 1.0, "momentum": -1.0,
                                           "nesterov": False, "weight_decay": 0.0})
    reference_optimizer = original.construct_optimizer(model=reference, optim_cfg=optim_cfg)
    port_optimizer = build_optimizer(classifier, 1e-3)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(1.0, dtype=torch.float))
    loss_fn = make_loss_fn("cpu", 1.0)
    reference.train()
    classifier.train()
    generator = torch.Generator().manual_seed(0)
    for _ in range(3):
        width = int(torch.randint(40, 90, (1,), generator=generator))
        x = torch.randn(6, width, channels, generator=generator)
        lengths = torch.tensor([width, width - 1, 30, 25, width - 5, 20])
        labels = torch.tensor([1, 0, 1, 0, 0, 1])
        loss_reference = criterion(reference(x.transpose(1, 2), tuple(lengths.tolist())).view(-1), labels.float())
        loss_port = loss_fn(classifier, {"x": x, "lengths": lengths, "labels": labels})
        assert torch.equal(loss_reference, loss_port)
        for optimizer, loss in ((reference_optimizer, loss_reference), (port_optimizer, loss_port)):
            optimizer.zero_grad()
            loss.backward()
            stable_clip_grad_norm_([p for g in optimizer.param_groups for p in g["params"] if p.grad is not None],
                                   max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()
    assert _states_equal({f"network.{k}": v for k, v in reference.state_dict().items()}, classifier.state_dict())


# ----------------------------------------------------------------------------- protocol
def _original_dataset(original, records, keys, t_useful):
    return original.ModelReadyDataset(
        shots=[records[k] for k in keys], inds=keys, end_cutoff=None, end_cutoff_timesteps=0,
        machine_hyperparameters={"cmod": 1.0, "d3d": 1.0, "east": 1.0},
        taus={"cmod": 10, "d3d": 75, "east": 200}, t_useful=t_useful, sliding_window_timesteps=1,
        return_time_until_disrupt=True, defer_sliding_window=True)


def test_training_lead_cutoff_matches_original(original):
    records = make_synthetic_records(40, 3, min_len=20, max_len=120, seed=5)
    splits = split_shots(records)
    horizon = 0.080
    reference = _original_dataset(original, records, splits["train"], horizon)
    scaler = reference.standardize()
    reference.apply_sliding_window_features()
    reference = original.TrainPositiveLeadCutoff(reference)
    port_scaler = fit_scaler(records, splits["train"], t_useful=horizon)
    port = ShotDataset(records, splits["train"], port_scaler, t_useful=horizon, truncate_at_horizon=True)
    np.testing.assert_array_equal(scaler.mean_, port_scaler.mean_)
    np.testing.assert_array_equal(scaler.scale_, port_scaler.scale_)
    assert len(reference) == len(port) > 0
    truncated = 0
    for index in range(len(port)):
        x, label, length, onset, deadline, ttd = reference[index]
        item = port[index]
        assert torch.equal(x, item["x"]) and int(length) == item["x"].shape[0]
        assert int(label.item()) == item["label"] and int(onset) == item["onset"] and int(deadline) == item["deadline"]
        assert torch.equal(ttd, item["time_until_disrupt"])
        truncated += int(item["label"] == 1 and item["x"].shape[0] < len(records[item["key"]]["data"]))
    assert truncated > 0


def test_prefix_deadline_monitor_matches_original(original):
    """``PrefixDeadlineAUROC`` (original) vs heep.training.monitor with the CCNN classifier."""
    records = make_synthetic_records(36, 3, min_len=600, max_len=760, seed=11)
    splits = split_shots(records)
    horizon = 0.040
    train = _original_dataset(original, records, splits["train"], horizon)
    scaler = train.standardize()
    monitor_reference = _original_dataset(original, records, splits["monitor"], horizon)
    monitor_reference.standardize_with_another_scaler(scaler)
    monitor_reference.apply_sliding_window_features()
    monitor_port = ShotDataset(records, splits["monitor"], fit_scaler(records, splits["train"], t_useful=horizon),
                               t_useful=horizon)
    assert len(monitor_port) == len(monitor_reference) >= 2

    torch.manual_seed(4)
    reference = original.network(3)
    classifier = CCNNClassifier(3)
    classifier.network.load_state_dict(reference.state_dict())
    first = collate([monitor_port[i] for i in range(min(50, len(monitor_port)))])
    reference.eval()
    classifier.eval()
    with torch.no_grad():  # sanity-check forward on the first monitor batch (kernel > 50 taps: FFT)
        reference(first["x"].transpose(1, 2), tuple(first["lengths"].tolist()))
        classifier(first["x"], first["lengths"])
    assert classifier.network.kernel_train_length == int(first["lengths"].max())

    unrolled, _ = original.build_prefix_final_outputs(reference, monitor_reference, records, "cpu",
                                                     min_prefix_length=15, prefix_batch_size=128,
                                                     preserve_raw_warning=True)
    expected = original.deadline_ranking_metrics(
        unrolled, t_useful=0.040, alarm_config={"smoothing": 1, "min_consecutive": 1, "cooldown": 0})["auroc"]
    loader = DataLoader(monitor_port, batch_size=50, shuffle=False, collate_fn=collate)
    metrics = monitor_metrics(classifier, loader, "cpu", h_true=horizon, deadline=0.040)
    assert metrics["deadline_auroc"] == pytest.approx(float(np.float32(expected)), abs=1e-6)

    predicted = predict_unrolled(classifier, monitor_port, records, device="cpu", batch_size=50)
    assert set(predicted) == set(unrolled)
    for shot_id, item in unrolled.items():
        np.testing.assert_allclose(predicted[shot_id]["proba_shot"], item["proba_shot"], rtol=0, atol=1e-7)
        np.testing.assert_array_equal(predicted[shot_id]["time_shot"], item["time_shot"])
        np.testing.assert_array_equal(predicted[shot_id]["warning_time_until_disrupt"],
                                      item["warning_time_until_disrupt"])
        assert predicted[shot_id]["label_shot"] == item["label_shot"]


# ----------------------------------------------------------------------------- configs
def _ccnn_resolved_configs():
    paths = []
    for path in glob.glob(str(ORIGINAL / "reports/**/fusiondp_resolved_config.yaml"), recursive=True):
        with open(path, encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
        if (config.get("model") or {}).get("type") == "ccnn":
            paths.append((path, config))
    return paths


def test_config_matches_paper_runs():
    runs = _ccnn_resolved_configs()
    if not runs:
        pytest.skip("no resolved CCNN configs of the original runs available")
    port = load_config(REPO / "configs/ccnn.yaml", "d3d", horizon_ms=40)
    net = port["network"]
    for path, config in runs:
        assert config["train"]["loss_type"] == "binary", path
        assert config["train"]["ccnn_training_protocol"] == "positive_training_prefix_cutoff_at_H", path
        assert config["train"]["prefix_deadline_monitor"] == {
            "enabled": True, "min_prefix_length": port["inference"]["min_prefix_length"],
            "prefix_batch_size": port["inference"]["prefix_batch_size"],
            "lead_time_seconds": port["train"]["monitor_deadline"]}, path
        assert config["dataset"]["augment"] is False and config["dataset"]["params"]["end_cutoff_timesteps"] == 0
        assert config["dataset"]["params"]["sliding_window_timesteps"] == 1
        assert config["dataset"]["params"]["case_number"] == 9
        assert round(config["dataset"]["params"]["t_useful"] * 1000) in port["horizons_ms"]
        assert config["dataset"]["params"]["t_useful"] == config["train"]["tls"]["h_true"]
        assert config["optimizer"]["name"] == "AdamW" and config["optimizer"]["lr"] == port["train"]["lr"]
        assert config["optimizer"]["weight_decay"] == 0.0 and config["optimizer"]["mask_lr_ratio"] == 1.0
        assert config["scheduler"]["name"] == "cosine"
        assert config["scheduler"]["warmup_epochs"] == port["train"]["warmup_epochs"]
        train = config["train"]
        assert (train["epochs"], train["batch_size"], train["grad_clip"], train["max_epochs_no_improvement"],
                train["pos_weight"]) == (port["train"]["epochs"], port["train"]["batch_size"],
                                         port["train"]["grad_clip"], port["train"]["patience"],
                                         port["train"]["pos_weight"])
        assert train["nonfinite_action"] == "stop_and_evaluate" and train["accumulate_grad_steps"] == 1
        assert not train["mixed_precision"]
        for key, value in NET.items():
            if key not in ("data_dim", "data_type"):
                assert config["net"][key] == value, (path, key)
        assert config["kernel"] == KERNEL and config["mask"] == MASK and config["conv"] == CONV, path
        assert (config["net"]["no_hidden"], config["net"]["no_blocks"]) == (net["hidden_channels"], net["num_blocks"])
        assert (config["kernel"]["no_hidden"], config["kernel"]["no_layers"], config["kernel"]["omega_0"]) == (
            net["kernel_hidden"], net["kernel_layers"], net["kernel_omega_0"])
        assert (config["mask"]["init_value"], config["mask"]["threshold"], config["conv"]["use_fft"]) == (
            net["mask_init_value"], net["mask_threshold"], net["use_fft"])
        split = config["dataset"]["params"]
        assert (split["val_calibration_fraction"], split["val_monitor_fraction"], split["test_fraction"]) == (
            port["data"]["calibration_fraction"], port["data"]["monitor_fraction"], port["data"]["test_fraction"])
