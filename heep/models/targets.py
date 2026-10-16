"""Training targets of the fixed-horizon EEP family.

All times are in seconds; ``time_until_disrupt`` (``R``) is ``+inf`` for
non-disruptive shots and padded timesteps.

* Hard EEP: ``q_kro(R) = 1{R <= H}`` with ``H = h_true`` (the cohort horizon).
* TLS: ``q_exp_param`` exponential smoothing between ``h_min`` and ``h_max``
  with rate ``gamma`` (25 s^-1): 1 for ``R <= h_min``, 0 for ``R > h_max``,
  ``exp(-gamma (R - d)) - exp(-gamma (h_max - d))`` in between, where ``d`` makes
  the curve continuous at ``h_min``.
  Port of ``ClassificationWrapper._tls_smoothing_target`` and
  ``_tls_hard_target`` (``fusion-dp/models/lightning_wrappers.py``).
* survTLS: horizon-truncated discrete hazards.  Port of
  ``fusion-dp/models/survtls.py``: a Gaussian-smoothed PMF over bins of width
  ``time_step``, the at-risk weight ``u_k = 1 - sum_{j<k} pmf_j`` (survival
  *before* bin ``k``) and hazard labels ``pmf_k / u_k``; the alarm score
  collapses the hazards to ``max_k q_exp(k dt) * F_k`` with ``F_k`` the
  cumulative failure probability.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import torch

TLS_EPS = 1.0e-8


# --------------------------------------------------------------------------
# Hard EEP / TLS
# --------------------------------------------------------------------------
def hard_target(time_until_disrupt, h_true, eps=TLS_EPS):
    """``1{R <= h_true}`` (``_tls_hard_target``); ``+inf`` gives 0."""
    return (time_until_disrupt <= h_true + eps).to(dtype=time_until_disrupt.dtype)


def tls_target(time_until_disrupt, smoothing_fn, *, h_true, h_min=None, h_max=None,
               gamma=25.0, eps=TLS_EPS):
    """Soft TLS target ``q(R)`` for ``smoothing_fn`` in ``{"q_kro", "q_exp_param"}``.

    ``h_min`` and ``h_max`` default to ``h_true`` as in the original config.
    """
    dt = torch.as_tensor(time_until_disrupt)
    h_min = h_true if h_min is None else h_min
    h_max = h_true if h_max is None else h_max
    h_true_t = torch.as_tensor(h_true, device=dt.device, dtype=dt.dtype)
    h_min_t = torch.as_tensor(h_min, device=dt.device, dtype=dt.dtype)
    h_max_t = torch.as_tensor(h_max, device=dt.device, dtype=dt.dtype)
    gamma_t = torch.as_tensor(max(float(gamma), eps), device=dt.device, dtype=dt.dtype)

    if smoothing_fn == "q_kro":
        target = (dt <= h_true_t + eps).to(dtype=dt.dtype)
    elif smoothing_fn == "q_exp_param":
        d = -(1.0 / gamma_t) * torch.log(
            (torch.exp(-gamma_t * h_min_t) - torch.exp(-gamma_t * h_max_t)).clamp_min(eps)
        )
        lower = -torch.exp(-gamma_t * (h_max_t - d))
        transition = torch.exp(-gamma_t * (dt - d)) + lower
        target = torch.where(
            dt <= h_min_t + eps,
            torch.ones_like(dt),
            torch.where(dt > h_max_t, torch.zeros_like(dt), transition),
        )
    else:
        raise ValueError(f"unsupported smoothing_fn: {smoothing_fn!r}")
    target = torch.where(torch.isfinite(dt), target, torch.zeros_like(target))
    return target.clamp(0.0, 1.0)


# --------------------------------------------------------------------------
# survTLS
# --------------------------------------------------------------------------
def horizon_bins(seconds: float, time_step_seconds: float) -> int:
    """Number of hazard bins covering ``seconds``: ``max(1, ceil(seconds / dt))``."""
    if float(seconds) <= 0:
        raise ValueError("survTLS horizon seconds must be positive")
    if float(time_step_seconds) <= 0:
        raise ValueError("survTLS time_step_seconds must be positive")
    return max(1, int(math.ceil(float(seconds) / float(time_step_seconds))))


def normal_cdf(value, mean, std):
    z = (value - mean) / (std * math.sqrt(2.0))
    return 0.5 * (1.0 + torch.erf(z))


def discrete_survival_hazard_targets(time_until_disrupt, num_bins, time_step_seconds,
                                     length_scale, eps=TLS_EPS):
    """Return ``(pmf, at_risk, hazard)``, each ``[..., num_bins]``.

    The event residual ``R`` (in bins, ``R / dt``) is smeared by a Gaussian of
    standard deviation ``(R / dt) / length_scale``; bin ``k`` (1-based) covers
    ``[k - 0.5, k + 0.5)``, the first bin absorbs everything below and the
    last bin everything above.  ``at_risk[k] = 1 - sum_{j<k} pmf[j]`` is the
    probability of still being at risk at the start of bin ``k`` (u_k), so
    ``sum_k u_k * BCE(hazard_k)`` is the expected discrete-time log-likelihood
    under the smoothed PMF.  Non-finite ``R`` gives zero PMF and hazard labels
    and ``u_k = 1``.
    """
    if int(num_bins) < 1:
        raise ValueError("survTLS num_bins must be positive")
    if float(length_scale) <= 0:
        raise ValueError("survTLS length_scale must be positive")

    dt = torch.as_tensor(float(time_step_seconds), dtype=time_until_disrupt.dtype,
                         device=time_until_disrupt.device)
    observed = torch.isfinite(time_until_disrupt)
    residual_bins = (time_until_disrupt / dt).clamp_min(float(eps))
    std = (residual_bins / float(length_scale)).clamp_min(float(eps))

    edges = torch.arange(1, int(num_bins) + 1, dtype=time_until_disrupt.dtype,
                         device=time_until_disrupt.device)
    lower = edges - 0.5
    upper = edges + 0.5
    mean = residual_bins.unsqueeze(-1)
    std = std.unsqueeze(-1)

    cdf_upper = normal_cdf(upper, mean, std)
    cdf_lower = normal_cdf(lower, mean, std)
    pmf = cdf_upper - cdf_lower
    pmf[..., 0] = cdf_upper[..., 0]
    pmf[..., -1] = 1.0 - cdf_lower[..., -1]
    pmf = torch.where(observed.unsqueeze(-1), pmf, torch.zeros_like(pmf))
    pmf = pmf.clamp(0.0, 1.0)

    cumulative = torch.cumsum(pmf, dim=-1)
    survival_after = (1.0 - cumulative).clamp_min(0.0)
    at_risk = torch.cat([torch.ones_like(survival_after[..., :1]), survival_after[..., :-1]], dim=-1)
    hazard = (pmf / at_risk.clamp_min(float(eps))).clamp(0.0, 1.0)
    return pmf, at_risk, hazard


def q_exp_weights(num_bins, time_step_seconds, h_max_seconds, gamma, *, dtype, device,
                  eps=TLS_EPS):
    """Priority weights ``q_exp(k dt)`` at bin end-times (1 at 0, 0 beyond ``h_max``)."""
    num_bins = int(num_bins)
    if num_bins < 1:
        raise ValueError("survTLS priority num_bins must be positive")
    gamma = max(float(gamma), float(eps))
    h_max_seconds = max(float(h_max_seconds), float(time_step_seconds))
    horizons = torch.arange(1, num_bins + 1, dtype=dtype, device=device) * float(time_step_seconds)
    gamma_t = torch.as_tensor(gamma, dtype=dtype, device=device)
    h_max = torch.as_tensor(h_max_seconds, dtype=dtype, device=device)
    d = -(1.0 / gamma_t) * torch.log((1.0 - torch.exp(-gamma_t * h_max)).clamp_min(float(eps)))
    offset = -torch.exp(-gamma_t * (h_max - d))
    weights = torch.exp(-gamma_t * (horizons - d)) + offset
    weights = torch.where(horizons <= h_max + float(eps), weights, torch.zeros_like(weights))
    return weights.clamp_min(0.0)


def priority_risk_from_hazard_logits(hazard_logits, time_step_seconds, h_max_seconds, gamma,
                                     eps=TLS_EPS):
    """survTLS alarm score ``max_k q_exp(k dt) * (1 - prod_{j<=k} (1 - h_j))``."""
    if hazard_logits.ndim != 3:
        raise ValueError("survTLS hazard logits must have shape [batch, time, horizon]")
    hazards = torch.sigmoid(hazard_logits).clamp(0.0, 1.0)
    survival = torch.cumprod((1.0 - hazards).clamp_min(float(eps)), dim=-1)
    cumulative_failure = 1.0 - survival
    weights = q_exp_weights(
        hazard_logits.shape[-1],
        time_step_seconds=time_step_seconds,
        h_max_seconds=h_max_seconds,
        gamma=gamma,
        dtype=hazard_logits.dtype,
        device=hazard_logits.device,
        eps=eps,
    )
    return (cumulative_failure * weights).max(dim=-1).values.clamp(0.0, 1.0)


@torch.no_grad()
def mean_hazard_labels_from_time_until(time_until_disrupts: Iterable[torch.Tensor],
                                       lengths: Iterable[int], num_bins, time_step_seconds,
                                       length_scale, eps=TLS_EPS):
    """Timestep-averaged hazard labels over a dataset (survTLS output-bias init)."""
    total = None
    count = 0
    for values, length in zip(time_until_disrupts, lengths):
        length = int(length)
        if length <= 0:
            continue
        dt = torch.as_tensor(values[:length], dtype=torch.float32)
        _, _, hazard = discrete_survival_hazard_targets(
            dt, num_bins=num_bins, time_step_seconds=time_step_seconds,
            length_scale=length_scale, eps=eps,
        )
        summed = hazard.sum(dim=0)
        total = summed if total is None else total + summed
        count += int(hazard.shape[0])
    if total is None or count <= 0:
        return torch.full((int(num_bins),), 0.5, dtype=torch.float32)
    return (total / float(count)).clamp(float(eps), 1.0 - float(eps))
