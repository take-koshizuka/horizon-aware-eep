"""Unit tests of the DSM / DCPH heads, losses and helpers (no original code needed)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from heep.models.dcph import BreslowBaseline, DCPHNetwork, cox_partial_likelihood, horizon_risk
from heep.models.dsm import DSMNetwork, dsm_nll_shotmean, weibull_log_terms
from heep.training.train_survival import survival_collate, survival_monitor_score, survival_targets

ENCODER = {"hidden_dim": 8, "mlp_hidden_dim": 6, "mlp_window_timesteps": 3, "gru_bptt_chunk_timesteps": 5}


def _items(lengths, seed=0, channels=3):
    rng = np.random.default_rng(seed)
    items = []
    for index, length in enumerate(lengths):
        label = index % 2
        time = (0.1 + 0.005 * np.arange(length)).astype(np.float32)
        ttd = (time[-1] + 0.002 - time).astype(np.float32) if label else np.full(length, np.inf, np.float32)
        durations, _, events = survival_targets(time, ttd, label)
        items.append({"x": torch.tensor(rng.normal(size=(length, channels)), dtype=torch.float32),
                      "label": label, "time_until_disrupt": torch.from_numpy(ttd), "shot_id": index,
                      "durations": torch.from_numpy(durations), "events": torch.from_numpy(events)})
    return items


def test_survival_targets():
    time = np.array([1.0, 1.005, 1.01], dtype=np.float32)
    d, w, e = survival_targets(time, np.array([0.03, 0.025, 0.02], np.float32), 1)
    np.testing.assert_allclose(d, [0.03, 0.025, 0.02], atol=1e-6)
    assert e.tolist() == [1.0, 1.0, 1.0]
    d, w, e = survival_targets(time, np.full(3, np.inf, np.float32), 0)
    assert e.tolist() == [0.0, 0.0, 0.0] and d[-1] == 1e-6 and w[-1] == np.float32(1e-6)


def test_weibull_terms_match_closed_form():
    shape, scale, t = torch.tensor([0.3], dtype=torch.float64), torch.tensor([1.2], dtype=torch.float64), \
        torch.tensor(0.07, dtype=torch.float64)
    log_f, log_s = weibull_log_terms(shape, scale, t)
    k, lam = math.exp(0.3), math.exp(1.2)
    assert float(log_s) == pytest.approx(-(lam * 0.07) ** k)
    assert float(log_f) == pytest.approx(math.log(k * lam * (lam * 0.07) ** (k - 1)) - (lam * 0.07) ** k)


def test_dsm_padding_invariance_causality_and_risk():
    items = _items([12, 20, 7])
    torch.manual_seed(0)
    model = DSMNetwork(3, ENCODER, k=3).double().eval()
    batch = survival_collate(items)
    loss = dsm_nll_shotmean(*model(batch["x"].double(), batch["lengths"]), batch["durations"],
                            batch["events"], batch["mask"])
    per_shot = []
    for item in items:
        single = survival_collate([item])
        per_shot.append(dsm_nll_shotmean(*model(single["x"].double(), single["lengths"]),
                                         single["durations"], single["events"], single["mask"]))
    torch.testing.assert_close(loss, torch.stack(per_shot).mean(), rtol=1e-12, atol=0)

    risk_40 = model.horizon_risk(batch["x"].double(), batch["lengths"], 0.04)
    risk_80 = model.horizon_risk(batch["x"].double(), batch["lengths"], 0.08)
    assert np.all((risk_40 >= 0) & (risk_40 <= 1)) and np.all(risk_80 >= risk_40)
    changed = batch["x"].double().clone()
    changed[1, 10:] += 5.0  # future inputs do not change earlier scores
    risk_changed = model.horizon_risk(changed, batch["lengths"], 0.04)
    np.testing.assert_array_equal(risk_changed[1, :10], risk_40[1, :10])


def test_cox_partial_likelihood_matches_breslow_definition():
    rng = np.random.default_rng(3)
    g = rng.normal(size=30)
    t = np.round(rng.uniform(0, 1, 30), 1)
    e = (rng.uniform(size=30) < 0.5).astype(float)
    expected = -sum(g[i] - math.log(np.exp(g[t >= t[i]]).sum()) for i in range(30) if e[i]) / e.sum()
    value = cox_partial_likelihood(torch.tensor(g), torch.tensor(t), torch.tensor(e))
    assert float(value) == pytest.approx(expected, rel=1e-12)
    # invariant to a constant shift of the log-risk
    assert float(cox_partial_likelihood(torch.tensor(g + 3.0), torch.tensor(t), torch.tensor(e))) == \
        pytest.approx(expected, rel=1e-10)


def test_breslow_definition_and_lookup():
    rng = np.random.default_rng(4)
    g = rng.normal(size=50)
    t = np.round(rng.uniform(0, 1, 50), 1)
    e = (rng.uniform(size=50) < 0.5).astype(float)
    baseline = BreslowBaseline.fit(g, e, t)
    for j, u in enumerate(baseline.unique_times):
        expected = sum(e[t == v].sum() / np.exp(g[t >= v]).sum() for v in baseline.unique_times[: j + 1])
        assert baseline.cum_baseline_hazard[j] == pytest.approx(expected, rel=1e-12)
    # first unique time >= H, clipped to the fitted range
    u = baseline.unique_times
    assert baseline.survival_at([u[2]])[0] == baseline.baseline_survival[2]
    assert baseline.survival_at([u[2] + 1e-9])[0] == baseline.baseline_survival[3]
    assert baseline.survival_at([100.0])[0] == baseline.baseline_survival[-1]
    risk = horizon_risk(np.array([-1.0, 0.0, 2.0], np.float32), baseline, 0.3)
    assert np.all(np.diff(risk) > 0) and np.all((risk >= 0) & (risk <= 1))
    restored = BreslowBaseline.from_state_dict(baseline.state_dict())
    np.testing.assert_array_equal(restored.baseline_survival, baseline.baseline_survival)


def test_dcph_network_masks_padding():
    batch = survival_collate(_items([5, 9]))
    torch.manual_seed(1)
    scores = DCPHNetwork(3, ENCODER)(batch["x"], batch["lengths"])
    assert scores.shape == (2, 9) and torch.all(scores[0, 5:] == 0)


def test_monitor_score_invalid_when_constant():
    risks = [np.full(10, 0.3), np.full(12, 0.3)]
    warnings = [np.linspace(0.1, 0.0, 10), np.full(12, np.inf)]
    score, details = survival_monitor_score(risks, warnings, [1, 0])
    assert score is None and details["finite_prediction_std"] <= 1e-12
    score, _ = survival_monitor_score([np.linspace(0, 1, 10), np.full(12, 0.3)], warnings, [1, 0])
    assert score == 1.0
