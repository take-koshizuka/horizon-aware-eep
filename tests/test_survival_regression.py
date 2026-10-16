"""Regression tests of DSM / DCPH against the research implementations.

The original code (``$HEEP_ORIGINAL_REPO``: the
vendored auton-survival package, ``src/disruption_detect`` and the top-level
``models`` package) is imported through ``sys.path`` inside this test module
only; the tests are skipped when it is not available.  Byte-code writing is
disabled so that the original repository is not modified.
"""

from __future__ import annotations

import os

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from heep.data.dataset import ShotDataset, fit_scaler
from heep.data.synthetic import make_synthetic_records
from heep.models.dcph import BreslowBaseline, DCPHNetwork, cox_partial_likelihood, survival_at_horizon
from heep.models.dsm import (
    DSMNetwork,
    dsm_nll_shotmean,
    pretrain_weibull,
    unconditional_weibull_nll_shotmean,
)
from heep.training.train_survival import (
    SurvivalShots,
    _make_optimization,
    alarm_scores,
    dcph_monitor_loss,
    dcph_scores,
    fit_breslow,
    survival_collate,
    survival_monitor_score,
    survival_targets,
    train_dcph,
    train_dsm,
)

ORIGINAL_ROOT = Path(os.environ.get("HEEP_ORIGINAL_REPO", "/nonexistent"))
pytestmark = pytest.mark.skipif(not ORIGINAL_ROOT.is_dir(), reason="research repository not available")

ENCODER = {
    "encoder": "gru_mlp",
    "hidden_dim": 8,
    "embedding_depth": 1,
    "recurrent_layers": 1,
    "gru_output_layer_norm": True,
    "gru_bptt_chunk_timesteps": 7,
    "mlp_window_timesteps": 3,
    "mlp_hidden_dim": 6,
    "mlp_depth": 2,
}


@pytest.fixture(scope="module")
def orig():
    """Namespace with the original functions/classes (imported via sys.path)."""
    sys.dont_write_bytecode = True
    for path in (ORIGINAL_ROOT / "auton-survival", ORIGINAL_ROOT, ORIGINAL_ROOT / "src"):
        if str(path) not in sys.path:
            sys.path.append(str(path))
    try:
        from auton_survival.models.cph.dcph_utilities import (
            fit_breslow_from_scores,
            partial_ll_loss,
            predict_survival,
        )
        from auton_survival.models.dsm import losses
        from auton_survival.models.dsm.utilities import (
            _get_padded_features,
            _get_padded_targets,
            pretrain_dsm,
        )
        from disruption_detect import auton_survival_adapter as adapter
        from disruption_detect.dsm_nll import (
            PrefixDsmNllShotMeanObjective,
            UnconditionalDsmNllShotMeanObjective,
        )
        from disruption_detect.prefix_dcph import PrefixDeepCoxPH, PrefixDeepCoxPHTorch
        from disruption_detect.prefix_dsm import (
            PrefixDeepSurvivalMachines,
            PrefixDeepSurvivalMachinesTorch,
        )
        from disruptionbench.shot_classification import deadline_ranking_metrics
    except Exception as exc:  # pragma: no cover - depends on the local environment
        pytest.skip(f"original implementation not importable: {exc}")
    spec = importlib.util.spec_from_file_location(
        "_original_lucas_processing", ORIGINAL_ROOT / "fusion-dp" / "datamodules" / "lucas_processing.py"
    )
    lucas = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lucas)
    return types.SimpleNamespace(
        fit_breslow_from_scores=fit_breslow_from_scores, partial_ll_loss=partial_ll_loss,
        predict_survival=predict_survival, losses=losses, _get_padded_features=_get_padded_features,
        _get_padded_targets=_get_padded_targets, pretrain_dsm=pretrain_dsm, adapter=adapter,
        PrefixDsmNllShotMeanObjective=PrefixDsmNllShotMeanObjective,
        UnconditionalDsmNllShotMeanObjective=UnconditionalDsmNllShotMeanObjective,
        PrefixDeepCoxPH=PrefixDeepCoxPH, PrefixDeepCoxPHTorch=PrefixDeepCoxPHTorch,
        PrefixDeepSurvivalMachines=PrefixDeepSurvivalMachines,
        PrefixDeepSurvivalMachinesTorch=PrefixDeepSurvivalMachinesTorch,
        deadline_ranking_metrics=deadline_ranking_metrics, lucas=lucas,
    )


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _dataset(n=14, seed=0, horizon=0.02, keys=None, scaler_keys=None):
    records = make_synthetic_records(n_shots=n, n_channels=3, min_len=20, max_len=50, seed=seed,
                                     disruptive_fraction=0.5)
    keys = sorted(records) if keys is None else keys
    scaler = fit_scaler(records, scaler_keys or keys, t_useful=horizon)
    return records, SurvivalShots(ShotDataset(records, keys, scaler, t_useful=horizon))


def _object_array(sequences):
    array = np.empty(len(sequences), dtype=object)
    for index, value in enumerate(sequences):
        array[index] = value
    return array


def _original_format(ds):
    xs = [ds.shots.xs[i].numpy().astype(np.float64) for i in range(len(ds))]
    ts = [ds.durations[i].numpy() for i in range(len(ds))]
    es = [ds.events[i].numpy() for i in range(len(ds))]
    return xs, ts, es


def _split(orig, ds):
    xs, ts, es = _original_format(ds)
    return orig.adapter.AutonSplit(x=np.concatenate(xs), t=np.concatenate(ts), e=np.concatenate(es),
                                   shot_ids=[], timesteps=np.zeros(0, dtype=int),
                                   x_sequences=xs, t_sequences=ts, e_sequences=es)


def _map_key(key):
    if key.startswith("encoder."):
        return "representation." + key[len("encoder."):]
    if key in ("shape.1", "scale.1"):
        return key[:-2]
    return key.replace(".1.0.", ".")


def _mapped_state(module):
    return {_map_key(k): v for k, v in module.state_dict().items()}


def _assert_same_state(original_module, ours, **tolerance):
    mapped = _mapped_state(original_module)
    state = ours.state_dict()
    assert set(mapped) == set(state)
    for key, value in mapped.items():
        if tolerance:
            torch.testing.assert_close(state[key], value.to(state[key].dtype), **tolerance)
        else:
            assert torch.equal(state[key], value.to(state[key].dtype)), key


# ---------------------------------------------------------------------------
# survival targets
# ---------------------------------------------------------------------------
def test_survival_targets_match_lucas_processing(orig):
    records = make_synthetic_records(n_shots=20, n_channels=2, seed=4, disruptive_fraction=0.5)
    # A disruptive shot whose remaining time is not exactly event - time (float32 rounding).
    records[0]["label"] = 1
    records[0]["time_until_disrupt"] = (records[0]["time"][-1] + 0.0123 - records[0]["time"]).astype(np.float32)
    for record in records.values():
        length = len(record["time"])
        expected_t, expected_e = orig.lucas.survival_targets_for_shot(record, length)
        durations, warning, events = survival_targets(record["time"], record["time_until_disrupt"], record["label"])
        np.testing.assert_array_equal(warning, expected_t.numpy().astype(float))
        np.testing.assert_array_equal(durations, np.maximum(expected_t.numpy().astype("float64"), 1e-6))
        np.testing.assert_array_equal(events, (expected_e.numpy().astype("float64") > 0.5).astype("float64"))


# ---------------------------------------------------------------------------
# DSM
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", [1, 3])
def test_dsm_initialisation_matches_original(orig, k):
    torch.manual_seed(11)
    original = orig.PrefixDeepSurvivalMachinesTorch(inputdim=3, k=k, sequence_encoder=ENCODER)
    torch.manual_seed(11)
    ours = DSMNetwork(3, ENCODER, k=k)
    _assert_same_state(original, ours)


@pytest.mark.parametrize("elbo", [False, True])
def test_dsm_loss_and_gradients_match_original(orig, elbo):
    _, ds = _dataset(n=10, seed=1)
    torch.manual_seed(5)
    original = orig.PrefixDeepSurvivalMachinesTorch(inputdim=3, k=3, sequence_encoder=ENCODER).double()
    with torch.no_grad():  # move away from the identical initial base parameters
        original.shape["1"].copy_(torch.tensor([-0.3, 0.2, 0.5]))
        original.scale["1"].copy_(torch.tensor([1.5, 2.0, 2.5]))
    ours = DSMNetwork(3, ENCODER, k=3).double()
    ours.load_state_dict(_mapped_state(original))
    original.train()
    ours.train()

    xs, ts, es = _original_format(ds)
    x = torch.from_numpy(orig._get_padded_features(_object_array(xs)))
    t = torch.from_numpy(orig._get_padded_targets(_object_array(ts)))
    e = torch.from_numpy(orig._get_padded_targets(_object_array(es)))
    expected, _ = orig.PrefixDsmNllShotMeanObjective()(original, x, t, e, elbo=elbo)
    expected.backward()

    batch = survival_collate([ds[i] for i in range(len(ds))])
    params = ours(batch["x"].double(), batch["lengths"])
    loss = dsm_nll_shotmean(*params, batch["durations"], batch["events"], batch["mask"], elbo=elbo)
    loss.backward()
    torch.testing.assert_close(loss, expected, rtol=1e-12, atol=0)
    grads = {_map_key(k): p.grad for k, p in original.named_parameters()}
    for name, parameter in ours.named_parameters():
        torch.testing.assert_close(parameter.grad, grads[name], rtol=1e-9, atol=1e-13)


def test_unconditional_loss_and_pretraining_match_pretrain_dsm(orig):
    _, train = _dataset(n=12, seed=2)
    _, valid = _dataset(n=6, seed=3)
    order = np.random.RandomState(0).permutation(len(train))
    t_train = torch.from_numpy(orig._get_padded_targets(_object_array([train.durations[i].numpy() for i in order])))
    e_train = torch.from_numpy(orig._get_padded_targets(_object_array([train.events[i].numpy() for i in order])))
    t_valid = torch.from_numpy(orig._get_padded_features(_object_array([d.numpy() for d in valid.durations])))
    e_valid = torch.from_numpy(orig._get_padded_features(_object_array([e.numpy() for e in valid.events])))

    shape = torch.tensor([0.3], dtype=torch.float64)
    scale = torch.tensor([2.0], dtype=torch.float64)
    holder = types.SimpleNamespace(get_shape_scale=lambda risk: (shape, scale), dist="Weibull")
    expected = orig.UnconditionalDsmNllShotMeanObjective()(holder, t_train, e_train)
    ours = unconditional_weibull_nll_shotmean(shape, scale, t_train[..., 0], e_train[..., 0])
    assert float(ours) == float(expected)

    settings = dict(n_iter=400, lr=1e-2, thres=1e-4, patience=3)
    torch.manual_seed(7)
    premodel, history = orig.pretrain_dsm(
        types.SimpleNamespace(dist="Weibull", risks=1, optimizer="Adam"), t_train, e_train, t_valid, e_valid,
        device="cpu", grad_clip=1.0, error_if_nonfinite=True, nonfinite_action="stop_and_evaluate",
        loss_fn=orig.UnconditionalDsmNllShotMeanObjective(), **settings)
    rng_original = torch.get_rng_state()
    torch.manual_seed(7)
    shape_h, scale_h, ours_history = pretrain_weibull(
        t_train[..., 0], e_train[..., 0], t_valid, e_valid, n_iter=400, lr=1e-2, threshold=1e-4,
        patience=3, grad_clip=1.0)
    assert ours_history["iterations"] == history["epochs_ran"]
    assert ours_history["stop_reason"] == history["stop_reason"]
    assert shape_h == float(premodel.shape["1"].detach())
    assert scale_h == float(premodel.scale["1"].detach())
    assert torch.equal(torch.get_rng_state(), rng_original)  # same RNG consumption


def test_dsm_horizon_risk_matches_original(orig):
    _, ds = _dataset(n=9, seed=6)
    torch.manual_seed(3)
    original = orig.PrefixDeepSurvivalMachinesTorch(inputdim=3, k=3, sequence_encoder=ENCODER).double().eval()
    with torch.no_grad():
        original.shape["1"].copy_(torch.tensor([-0.2, 0.1, 0.4]))
        original.scale["1"].copy_(torch.tensor([2.0, 2.5, 3.0]))
    ours = DSMNetwork(3, ENCODER, k=3).double().eval()
    ours.load_state_dict(_mapped_state(original))
    xs, _, _ = _original_format(ds)
    batch = survival_collate([ds[i] for i in range(len(ds))])
    for horizon in (0.02, 0.04, 0.12):
        expected = orig.adapter._predict_recurrent_dsm_risk_horizon(
            original, xs, [np.arange(len(x)) for x in xs], horizon, chunk_size=64)
        risk = ours.horizon_risk(batch["x"].double(), batch["lengths"], horizon)
        flat = np.concatenate([risk[i, :n] for i, n in enumerate(batch["lengths"].tolist())])
        np.testing.assert_allclose(flat, expected, rtol=1e-12, atol=1e-15)
        log_s = orig.losses.predict_cdf(original, torch.from_numpy(orig._get_padded_features(_object_array(xs))),
                                        [horizon])[0]
        np.testing.assert_allclose(flat, np.clip(1 - np.exp(log_s), 0, 1), rtol=1e-12, atol=1e-15)


def test_monitor_score_matches_disruptionbench(orig):
    rng = np.random.default_rng(0)
    _, ds = _dataset(n=16, seed=8, horizon=0.04)
    risks = [rng.uniform(size=len(ds.durations[i])) for i in range(len(ds))]
    score, details = survival_monitor_score(risks, ds.warnings, ds.labels, 0.04)
    unrolled = {
        str(i): {"proba_shot": risks[i], "label_shot": int(ds.labels[i]),
                 "warning_time_until_disrupt": ds.warnings[i] if ds.labels[i] else np.full(len(risks[i]), np.inf),
                 "time_until_disrupt": ds.warnings[i] if ds.labels[i] else np.full(len(risks[i]), np.inf)}
        for i in range(len(ds))
    }
    expected = orig.deadline_ranking_metrics(unrolled, t_useful=0.04,
                                             alarm_config={"smoothing": 1, "min_consecutive": 1, "cooldown": 0})
    assert score == pytest.approx(expected["auroc"], abs=0)


# ---------------------------------------------------------------------------
# DCPH
# ---------------------------------------------------------------------------
def test_dcph_initialisation_matches_original(orig):
    torch.manual_seed(13)
    original = orig.PrefixDeepCoxPHTorch(inputdim=3, sequence_encoder=ENCODER)
    torch.manual_seed(13)
    ours = DCPHNetwork(3, ENCODER)
    _assert_same_state(original, ours)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("reduction", ["mean_events", "sum"])
def test_partial_likelihood_matches_original(orig, dtype, reduction):
    rng = np.random.default_rng(1)
    n = 400
    durations = np.round(rng.uniform(1e-6, 0.3, n), 2)  # many ties
    events = (rng.uniform(size=n) < 0.3).astype(float)
    scores = rng.normal(size=n)
    a = torch.tensor(scores, dtype=dtype, requires_grad=True)
    b = torch.tensor(scores, dtype=dtype, requires_grad=True)
    expected = orig.partial_ll_loss(a, torch.tensor(durations, dtype=dtype), torch.tensor(events, dtype=dtype),
                                    eps=0.0, reduction=reduction)
    ours = cox_partial_likelihood(b, torch.tensor(durations, dtype=dtype), torch.tensor(events, dtype=dtype),
                                  reduction=reduction)
    assert torch.equal(ours, expected)
    expected.backward()
    ours.backward()
    assert torch.equal(a.grad, b.grad)


@pytest.mark.parametrize("tie_decimals", [None, 2])
def test_breslow_matches_sksurv(orig, tie_decimals):
    rng = np.random.default_rng(2)
    n = 3000
    times = rng.uniform(1e-6, 1.0, n).astype(np.float32).astype(np.float64)
    if tie_decimals is not None:
        times = np.round(times, tie_decimals)
    events = (rng.uniform(size=n) < 0.2).astype(float)
    scores = rng.normal(scale=2.0, size=n).astype(np.float32).astype(np.float64)
    expected = orig.fit_breslow_from_scores(scores, times, events)
    ours = BreslowBaseline.fit(scores, events, times)
    np.testing.assert_array_equal(ours.unique_times, expected.baseline_survival_.x)
    np.testing.assert_array_equal(ours.cum_baseline_hazard, expected.cum_baseline_hazard_.y)
    np.testing.assert_array_equal(ours.baseline_survival, expected.baseline_survival_.y)


def test_dcph_monitor_quantities_match_adapter(orig):
    _, train = _dataset(n=14, seed=9, horizon=0.04)
    _, monitor = _dataset(n=8, seed=10, horizon=0.04)
    torch.manual_seed(4)
    original = orig.PrefixDeepCoxPHTorch(inputdim=3, sequence_encoder=ENCODER).float()
    with torch.no_grad():
        original.expert.weight.mul_(5.0)
    ours = DCPHNetwork(3, ENCODER).float()
    ours.load_state_dict(_mapped_state(original))
    train_split, monitor_split = _split(orig, train), _split(orig, monitor)

    expected_loss = orig.adapter._prefix_dcph_partial_likelihood(original, monitor_split, chunk_size=4096)
    scores = dcph_scores(ours, monitor, "cpu")
    assert np.concatenate(scores).dtype == np.float32
    assert dcph_monitor_loss(scores, monitor) == pytest.approx(expected_loss, rel=1e-6, abs=0)

    expected_spline = orig.adapter._fit_prefix_dcph_breslow(original, train_split, chunk_size=4096)
    baseline = fit_breslow(ours, train, "cpu")
    np.testing.assert_array_equal(baseline.unique_times, expected_spline.baseline_survival_.x)
    np.testing.assert_allclose(baseline.baseline_survival, expected_spline.baseline_survival_.y, rtol=1e-6)

    padded = torch.from_numpy(orig._get_padded_features(_object_array(monitor_split.x_sequences))).float()
    with torch.no_grad():
        original_scores = original.eval()(padded).numpy().reshape(-1)
    reference = BreslowBaseline(expected_spline.baseline_survival_.x, expected_spline.cum_baseline_hazard_.y)
    np.testing.assert_array_equal(reference.baseline_survival, expected_spline.baseline_survival_.y)
    for horizon in (0.02, 0.04, float(baseline.unique_times[5]), 1.0e-9, 10.0):
        # identical scores and baseline -> identical survival (first baseline time >= H)
        direct = orig.predict_survival((original, expected_spline), padded, [horizon]).reshape(-1)
        np.testing.assert_array_equal(survival_at_horizon(original_scores, reference, horizon), direct)
        # the monitor path of the adapter vs ours (scores from separately batched forward passes)
        expected_risk = orig.adapter._predict_prefix_dcph_risk_horizon(
            original, expected_spline, monitor_split.x_sequences, horizon, chunk_size=4096)
        risk = np.concatenate([np.clip(1 - survival_at_horizon(s, baseline, horizon), 0, 1) for s in scores])
        np.testing.assert_allclose(risk, expected_risk, rtol=1e-5, atol=1e-9)


# ---------------------------------------------------------------------------
# training loops and final prediction path
# ---------------------------------------------------------------------------
TRAIN_CFG = {"lr": 3e-3, "batch_size": 4, "epochs": 3, "warmup_epochs": 1, "grad_clip": 1.0,
             "patience": 100, "monitor_deadline": 0.04}


def _train_monitor_sets(horizon):
    records = make_synthetic_records(n_shots=20, n_channels=3, min_len=20, max_len=45, seed=21,
                                     disruptive_fraction=0.5)
    keys = sorted(records)
    train_keys, monitor_keys = keys[:14], keys[14:]
    scaler = fit_scaler(records, train_keys, t_useful=horizon)
    train = SurvivalShots(ShotDataset(records, train_keys, scaler, t_useful=horizon))
    monitor = SurvivalShots(ShotDataset(records, monitor_keys, scaler, t_useful=horizon))
    return train, monitor


def test_train_dsm_matches_original_fit(orig):
    horizon, seed = 0.02, 3
    train, monitor = _train_monitor_sets(horizon)
    pretrain = {"iters": 60, "lr": 1e-2, "threshold": 1e-4, "patience": 3}

    np.random.seed(seed)
    torch.manual_seed(seed)
    ours = DSMNetwork(3, ENCODER, k=2)
    summary = train_dsm(ours, train, monitor, seed=seed, horizon=horizon, train_cfg=TRAIN_CFG,
                        pretrain_cfg=pretrain, monitor=False, verbose=False)

    tx, tt, te = (_object_array(v) for v in _original_format(train))
    vx, vt, ve = (_object_array(v) for v in _original_format(monitor))
    model = orig.PrefixDeepSurvivalMachines(k=2, sequence_encoder=ENCODER, distribution="Weibull", random_seed=seed)
    model.fit(tx, tt, te, val_data=(vx, vt, ve), iters=TRAIN_CFG["epochs"], learning_rate=TRAIN_CFG["lr"],
              batch_size=TRAIN_CFG["batch_size"], elbo=False, optimizer="Adam", device="cpu",
              patience=TRAIN_CFG["patience"], pretrain_iters=pretrain["iters"],
              pretrain_learning_rate=pretrain["lr"], pretrain_threshold=pretrain["threshold"],
              pretrain_patience=pretrain["patience"], loss_fn=orig.PrefixDsmNllShotMeanObjective(),
              loss_name="dsm", pretrain_loss_fn=orig.UnconditionalDsmNllShotMeanObjective(),
              grad_clip=TRAIN_CFG["grad_clip"], nonfinite_action="stop_and_evaluate",
              training_components_factory=lambda m: _make_optimization(m, len(train), TRAIN_CFG))
    history = model.training_history_
    assert summary["pretraining"]["iterations"] == history["pretraining"]["epochs_ran"]
    assert summary["best_epoch"] == history["checkpoint_selection"]["best_epoch"]
    assert summary["best_score"] == pytest.approx(history["checkpoint_selection"]["best_score"], rel=1e-10)
    _assert_same_state(model.torch_model, ours, rtol=1e-8, atol=1e-10)

    # Final prediction path (AutonSurvivalModel.predict_risk_horizon) with identical weights.
    ours.load_state_dict(_mapped_state(model.torch_model))
    wrapper = orig.adapter.AutonSurvivalModel(model, "dsm", metadata={"dsm_architecture": "prefix",
                                                                       "horizon_seconds": horizon})
    batch = survival_collate([monitor[i] for i in range(len(monitor))])
    expected = wrapper.predict_risk_horizon(batch["x"].transpose(1, 2), batch["lengths"]).numpy()
    scores = alarm_scores(ours.eval(), "dsm", batch["x"], batch["lengths"], horizon=horizon)
    for row, length in enumerate(batch["lengths"].tolist()):
        np.testing.assert_array_equal(scores[row, :length], expected[row, :length].astype(float))


def test_train_dcph_matches_original_fit(orig):
    horizon, seed = 0.04, 2
    train, monitor = _train_monitor_sets(horizon)
    np.random.seed(seed)
    torch.manual_seed(seed)
    ours = DCPHNetwork(3, ENCODER)
    summary, baseline = train_dcph(ours, train, monitor, seed=seed, horizon=horizon, train_cfg=TRAIN_CFG,
                                   monitor=False, verbose=False)

    train_split, monitor_split = _split(orig, train), _split(orig, monitor)
    tx, tt, te = (_object_array(v) for v in _original_format(train))
    vx, vt, ve = (_object_array(v) for v in _original_format(monitor))
    model = orig.PrefixDeepCoxPH(sequence_encoder=ENCODER, random_seed=seed)
    model.fit(tx, tt, te, val_data=(vx, vt, ve), iters=TRAIN_CFG["epochs"], learning_rate=TRAIN_CFG["lr"],
              batch_size=TRAIN_CFG["batch_size"], optimizer="Adam", device="cpu", patience=TRAIN_CFG["patience"],
              risk_set_mode="minibatch", loss_reduction="mean_events", grad_clip=TRAIN_CFG["grad_clip"],
              nonfinite_action="stop_and_evaluate", tie_eps=0.0, restore_best_state=True,
              validation_loss_fn=lambda m: orig.adapter._prefix_dcph_partial_likelihood(m, monitor_split, 4096),
              breslow_fit_fn=lambda m: orig.adapter._fit_prefix_dcph_breslow(m, train_split, 4096),
              training_components_factory=lambda m: _make_optimization(m, len(train), TRAIN_CFG))
    network, spline = model.torch_model
    history = model.training_history_
    assert summary["best_epoch"] == history["checkpoint_selection"]["best_epoch"]
    assert summary["best_score"] == pytest.approx(history["checkpoint_selection"]["best_score"], rel=1e-5)
    # Biases that only add a constant to every log-risk (LayerNorm output bias, last
    # window-MLP bias) are not identified by the partial likelihood: their gradient
    # is rounding noise, which Adam turns into +-lr steps.  Compare everything else,
    # and the shift-invariant horizon risk.
    mapped, state = _mapped_state(network), ours.state_dict()
    free = {"representation.gru_output_norm.bias", "representation.window_mlp.mlp.embedding_layer.4.bias"}
    for key in set(state) - free:
        torch.testing.assert_close(state[key], mapped[key], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(baseline.unique_times, spline.baseline_survival_.x)
    trained_risk = np.concatenate([np.clip(1 - survival_at_horizon(s, baseline, horizon), 0, 1)
                                   for s in dcph_scores(ours, monitor, "cpu")])
    expected_risk = orig.adapter._predict_prefix_dcph_risk_horizon(network, spline, monitor_split.x_sequences,
                                                                    horizon, chunk_size=4096)
    np.testing.assert_allclose(trained_risk, expected_risk, rtol=1e-4, atol=1e-7)

    # Final prediction path with identical weights and baseline.
    ours.load_state_dict(_mapped_state(network))
    baseline = BreslowBaseline(spline.baseline_survival_.x, spline.cum_baseline_hazard_.y)
    wrapper = orig.adapter.AutonSurvivalModel(model, "dcph", metadata={"dcph_architecture": "prefix",
                                                                        "horizon_seconds": horizon})
    batch = survival_collate([monitor[i] for i in range(len(monitor))])
    expected = wrapper.predict_risk_horizon(batch["x"].transpose(1, 2), batch["lengths"]).numpy()
    scores = alarm_scores(ours.eval(), "dcph", batch["x"], batch["lengths"], horizon=horizon, baseline=baseline)
    for row, length in enumerate(batch["lengths"].tolist()):
        np.testing.assert_allclose(scores[row, :length], expected[row, :length].astype(float), rtol=1e-6, atol=1e-7)
