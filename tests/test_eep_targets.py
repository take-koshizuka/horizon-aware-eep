"""Tests for heep.models.targets and heep.models.losses."""

import math

import numpy as np
import pytest
import torch

from heep.models.losses import masked_shotmean, survtls_sequence_loss, tls_sequence_loss
from heep.models.targets import (
    discrete_survival_hazard_targets,
    hard_target,
    horizon_bins,
    mean_hazard_labels_from_time_until,
    priority_risk_from_hazard_logits,
    q_exp_weights,
    tls_target,
)

INF = float("inf")


def test_hard_target_and_q_kro():
    r = torch.tensor([0.0, 0.039, 0.04, 0.0400001, 0.2, INF])
    expected = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    assert torch.equal(hard_target(r, 0.04), expected)
    assert torch.equal(tls_target(r, "q_kro", h_true=0.04, h_max=0.12), expected)


def test_q_exp_param_shape():
    h_min, h_max, gamma = 0.04, 0.12, 25.0
    r = torch.linspace(0.0, 0.2, 2001, dtype=torch.float64)
    q = tls_target(r, "q_exp_param", h_true=h_min, h_min=h_min, h_max=h_max, gamma=gamma)
    assert torch.all(q[r <= h_min] == 1.0)
    assert torch.all(q[r > h_max] == 0.0)
    middle = (r > h_min) & (r <= h_max)
    assert torch.all(torch.diff(q[middle]) <= 0)
    # closed form inside the window
    d = -math.log(math.exp(-gamma * h_min) - math.exp(-gamma * h_max)) / gamma
    expected = torch.exp(-gamma * (r[middle] - d)) - math.exp(-gamma * (h_max - d))
    torch.testing.assert_close(q[middle], expected)
    assert float(tls_target(torch.tensor([INF]), "q_exp_param", h_true=0.04, h_max=0.12)[0]) == 0.0
    with pytest.raises(ValueError):
        tls_target(r, "q_sigmoid_param", h_true=0.04)


def test_survtls_targets_use_at_risk_weights():
    r = torch.tensor([[0.0, 0.003, 0.0125, 0.05, INF]], dtype=torch.float64)
    pmf, at_risk, hazard = discrete_survival_hazard_targets(r, num_bins=8, time_step_seconds=0.005,
                                                            length_scale=10.0)
    assert pmf.shape == (1, 5, 8)
    torch.testing.assert_close(pmf[0, :4].sum(-1), torch.ones(4, dtype=torch.float64))
    # u_k = 1 - sum_{j<k} pmf_j (survival before bin k), u_1 = 1
    cumulative_before = torch.cumsum(pmf, -1) - pmf
    torch.testing.assert_close(at_risk, (1.0 - cumulative_before).clamp_min(0.0))
    assert torch.all(at_risk[..., 0] == 1.0)
    finite = at_risk > 1e-8
    torch.testing.assert_close(hazard[finite], (pmf / at_risk)[finite].clamp(0, 1))
    # R = 0 puts all mass in the first bin; R = inf gives no event and u = 1
    assert float(pmf[0, 0, 0]) == pytest.approx(1.0)
    assert torch.all(pmf[0, 4] == 0) and torch.all(hazard[0, 4] == 0) and torch.all(at_risk[0, 4] == 1)
    # R = 50 ms = bin 10 lies beyond the 8 output bins: last bin absorbs the tail
    assert float(pmf[0, 3, -1]) > 0.5


def test_horizon_bins_and_priority_weights():
    assert horizon_bins(0.12, 0.005) == 24
    assert horizon_bins(0.12, 0.001) == 120
    assert horizon_bins(0.001, 0.005) == 1
    w = q_exp_weights(24, 0.005, 0.04, 25.0, dtype=torch.float64, device="cpu")
    assert torch.all(w[8:] == 0)  # beyond h_max (bin end-times > 40 ms) and at h_max
    assert torch.all(torch.diff(w[:8]) < 0) and float(w[0]) < 1.0
    logits = torch.randn(2, 7, 24)
    risk = priority_risk_from_hazard_logits(logits, 0.005, 0.04, 25.0)
    assert risk.shape == (2, 7) and torch.all((risk >= 0) & (risk <= 1))
    # very large hazards -> F_k ~ 1, risk -> max weight (first bin)
    risk_max = priority_risk_from_hazard_logits(torch.full((1, 1, 24), 30.0), 0.005, 0.04, 25.0)
    assert float(risk_max) == pytest.approx(float(w.max()), rel=1e-5)


def test_mean_hazard_labels():
    values = [torch.tensor([INF, INF]), torch.tensor([0.01, 0.005, 0.0])]
    means = mean_hazard_labels_from_time_until(values, [2, 3], num_bins=4, time_step_seconds=0.005,
                                               length_scale=10.0)
    _, _, hz = discrete_survival_hazard_targets(values[1], 4, 0.005, 10.0)
    torch.testing.assert_close(means, (hz.sum(0) / 5).clamp(1e-8, 1 - 1e-8))


def test_masked_shotmean_averages_time_then_shots():
    values = torch.tensor([[1.0, 3.0, 100.0], [2.0, 2.0, 2.0]])
    mask = torch.tensor([[True, True, False], [True, True, True]])
    assert float(masked_shotmean(values, mask)) == pytest.approx((2.0 + 2.0) / 2)


def test_tls_loss_matches_manual_bce_and_ignores_padding():
    torch.manual_seed(0)
    logits = torch.randn(2, 6)
    ttd = torch.tensor([[0.1, 0.08, 0.06, 0.04, 0.02, 0.0], [INF] * 6])
    lengths = torch.tensor([6, 4])
    loss = tls_sequence_loss(logits, lengths, ttd, smoothing_fn="q_exp_param", h_true=0.04,
                             h_min=0.04, h_max=0.12, gamma=25.0)
    q = tls_target(ttd, "q_exp_param", h_true=0.04, h_min=0.04, h_max=0.12)
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, q, reduction="none")
    manual = (bce[0].mean() + bce[1, :4].mean()) / 2
    torch.testing.assert_close(loss, manual)
    logits2 = logits.clone()
    logits2[1, 4:] = 1e3
    assert torch.equal(loss, tls_sequence_loss(logits2, lengths, ttd, smoothing_fn="q_exp_param",
                                               h_true=0.04, h_min=0.04, h_max=0.12))


def test_survtls_loss_truncates_at_horizon():
    torch.manual_seed(1)
    logits = torch.randn(2, 5, 24)
    ttd = torch.tensor([[0.02, 0.015, 0.01, 0.005, 0.0], [INF] * 5])
    lengths = torch.tensor([5, 3])
    loss = survtls_sequence_loss(logits, lengths, ttd, time_step_seconds=0.005, h_true=0.04,
                                 length_scale=10.0)
    n = horizon_bins(0.04, 0.005)
    assert n == 8
    _, u, hz = discrete_survival_hazard_targets(ttd, 24, 0.005, 10.0)
    values = torch.nn.functional.binary_cross_entropy_with_logits(logits[..., :n], hz[..., :n],
                                                                  reduction="none")
    per_t = (values * u[..., :n]).sum(-1)
    manual = (per_t[0].mean() + per_t[1, :3].mean()) / 2
    torch.testing.assert_close(loss, manual)
    # bins beyond the loss horizon receive no gradient
    logits.requires_grad_(True)
    survtls_sequence_loss(logits, lengths, ttd, time_step_seconds=0.005, h_true=0.04).backward()
    assert torch.all(logits.grad[..., 8:] == 0) and torch.any(logits.grad[..., :8] != 0)
    assert np.isfinite(float(loss))
