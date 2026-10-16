"""Sequence losses of the fixed-horizon EEP family.

Ports of ``ClassificationWrapper._masked_shotmean``, ``_tls_sequence_loss``
(``loss_type=tls``) and ``_survtls_sequence_loss`` from
``fusion-dp/models/lightning_wrappers.py``.  Every loss is a per-timestep
loss averaged first over the timesteps of each shot and then over shots.
"""

from __future__ import annotations

import torch

from .targets import (
    TLS_EPS,
    discrete_survival_hazard_targets,
    horizon_bins,
    tls_target,
)


def sequence_mask(lengths, width, device=None):
    """Boolean ``[B, width]`` mask, True at ``t < lengths[b]``."""
    lengths = torch.as_tensor(lengths, device=device, dtype=torch.long)
    steps = torch.arange(width, device=lengths.device).unsqueeze(0)
    return steps < lengths.unsqueeze(1)


def masked_shotmean(values, mask):
    """Mean over valid timesteps of each shot, then mean over shots with >= 1 step."""
    mask = mask.to(dtype=values.dtype)
    counts = mask.sum(dim=1)
    per_shot = (values * mask).sum(dim=1) / counts.clamp_min(1.0)
    valid = counts > 0
    return per_shot[valid].mean() if valid.any() else values.sum() * 0.0


def tls_sequence_loss(logits, lengths, time_until_disrupt, *, smoothing_fn, h_true,
                      h_min=None, h_max=None, gamma=25.0, pos_weight=1.0, eps=TLS_EPS):
    """Shot-averaged BCE between ``logits [B, T]`` and the TLS target ``q(R)``.

    ``smoothing_fn="q_kro"`` is Hard EEP (target ``1{R <= h_true}``) and
    ``"q_exp_param"`` is TLS.  ``pos_weight`` is 1 in every paper run.
    """
    if logits.ndim != 2:
        raise ValueError("TLS losses require logits with shape [batch, time]")
    time_until_disrupt = time_until_disrupt.to(device=logits.device, dtype=logits.dtype)
    mask = sequence_mask(lengths, logits.shape[1], logits.device)
    targets = tls_target(time_until_disrupt, smoothing_fn, h_true=h_true, h_min=h_min,
                         h_max=h_max, gamma=gamma, eps=eps)
    values = torch.nn.functional.binary_cross_entropy_with_logits(
        logits,
        targets,
        reduction="none",
        pos_weight=torch.as_tensor(pos_weight, device=logits.device, dtype=logits.dtype),
    )
    return masked_shotmean(values, mask)


def survtls_sequence_loss(hazard_logits, lengths, time_until_disrupt, *, time_step_seconds,
                          h_true, length_scale=10.0, eps=TLS_EPS):
    """survTLS loss on ``hazard_logits [B, T, K]``.

    Per timestep: ``sum_{k <= L} u_k * BCE(logit_k, hazard_k)`` with
    ``L = min(K, ceil(h_true / dt))`` (the loss horizon), the at-risk weight
    ``u_k = 1 - sum_{j<k} pmf_j`` and smoothed hazard labels; then shot mean.
    """
    if hazard_logits.ndim != 3:
        raise ValueError("survTLS loss requires logits with shape [batch, time, horizon]")
    time_until_disrupt = time_until_disrupt.to(device=hazard_logits.device, dtype=hazard_logits.dtype)
    mask = sequence_mask(lengths, hazard_logits.shape[1], hazard_logits.device)
    _, at_risk, hazard_targets = discrete_survival_hazard_targets(
        time_until_disrupt,
        num_bins=hazard_logits.shape[-1],
        time_step_seconds=time_step_seconds,
        length_scale=length_scale,
        eps=eps,
    )
    loss_bins = min(hazard_logits.shape[-1], horizon_bins(h_true, time_step_seconds))
    logits = hazard_logits[..., :loss_bins]
    targets = hazard_targets[..., :loss_bins]
    weights = at_risk[..., :loss_bins]
    values = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    per_timestep = (values * weights).sum(dim=-1)
    return masked_shotmean(per_timestep, mask)
