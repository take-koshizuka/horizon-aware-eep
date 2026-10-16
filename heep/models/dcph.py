"""Deep Cox proportional hazards (DCPH) on top of the shared causal encoder.

Port of the prefix DCPH of the research repository:

* ``src/disruption_detect/prefix_dcph.py::PrefixDeepCoxPHTorch`` (encoder +
  bias-free linear log-risk ``g(z)``);
* ``auton-survival/auton_survival/models/cph/dcph_utilities.py``
  (``partial_ll_loss``, ``fit_breslow_from_scores``, ``predict_survival``) as
  patched in the research repository;
* ``src/disruption_detect/auton_survival_adapter.py``
  (``_prefix_dcph_partial_likelihood``, ``_fit_prefix_dcph_breslow``,
  ``_predict_prefix_dcph_risk_horizon``).

Objective (:func:`cox_partial_likelihood`).  Negative Cox partial
log-likelihood over the valid landmarks of a mini-batch of shots, i.e. the
risk set of a landmark with residual time ``R`` is every landmark of the batch
with residual time ``>= R``.  Ties use the Breslow approximation (every event
in a tied group sees the same denominator) and no random jitter
(``tie_eps = 0`` in every paper run).  ``reduction='mean_events'`` divides by
the number of events.  Disruptive landmarks are events, non-disruptive ones
are censored at the end of the shot.

Baseline (:class:`BreslowBaseline`).  The Breslow estimator of the baseline
cumulative hazard ``Lambda_0`` is fitted (float64) on the log-risks of all
training landmarks:
``Lambda_0(t) = sum_{u_j <= t} d_j / sum_{i: R_i >= u_j} exp(g_i)``,
``S_0 = exp(-Lambda_0)``, at the sorted unique residual times ``u_j``.  The
implementation is written from this definition; its floating-point order
(stable sort, total sum, sequential subtraction of tied-group sums, cumulative
sum) reproduces ``sksurv.linear_model.coxph.BreslowEstimator`` (scikit-survival
0.26, used by the research code) exactly, which the regression tests check.

Horizon risk (:func:`horizon_risk`).  ``1 - S_0(u*)^{exp(g)}`` clipped to
``[0, 1]``, where ``u*`` is the first baseline time ``>= H`` (clipped to the
fitted range): the historical pandas ``bfill``/``ffill`` lookup of
auton-survival's ``predict_survival``.  ``exp(g)`` is computed in the dtype of
the network output (float32) as in the original.  ``H`` only enters through
``S_0(u*)``, so it changes the training cohort (eligibility) but not the
ranking of landmarks.

Credit: adapted from auton-survival (https://github.com/autonlab/auton-survival),
MIT License, Copyright (c) 2020 Carnegie Mellon University, Auton Lab.  The
full permission notice is reproduced in :mod:`heep.models.dsm`.
"""

from __future__ import annotations

import numpy as np
import torch

from .encoder import build_encoder


class DCPHNetwork(torch.nn.Module):
    """Shared causal encoder followed by a scalar log-risk ``g(z_t)``.

    Construction order (encoder, then ``expert = Linear(D, 1, bias=False)``)
    matches ``PrefixDeepCoxPHTorch``.  Trained in float32.
    """

    def __init__(self, input_dim: int, encoder_config: dict | None = None):
        super().__init__()
        self.representation = build_encoder(input_dim, encoder_config)
        self.expert = torch.nn.Linear(self.representation.output_dim, 1, bias=False)

    def forward(self, x, lengths=None):
        """Log-risk ``[B, T]`` (zero beyond ``lengths``)."""
        z = self.representation(x, lengths)
        scores = self.expert(z).squeeze(-1)
        if lengths is not None:
            lengths = torch.as_tensor(lengths, device=scores.device, dtype=torch.long)
            steps = torch.arange(scores.shape[1], device=scores.device).unsqueeze(0)
            scores = scores.masked_fill(steps >= lengths.unsqueeze(1), 0.0)
        return scores


def cox_partial_likelihood(log_risk, durations, events, reduction: str = "mean_events"):
    """Negative Cox partial log-likelihood with Breslow ties (no jitter).

    Port of ``partial_ll_loss(..., eps=0.0)``.  All inputs are flat
    ``[N]``; landmarks with a non-finite duration or event are dropped (their
    log-risks must already be excluded by the caller, as in the original).
    Sorting is by descending residual time with a stable sort, so equal times
    keep the input (shot-major, time-ascending) order.
    """
    log_risk = torch.as_tensor(log_risk).reshape(-1)
    durations = torch.as_tensor(durations, dtype=log_risk.dtype, device=log_risk.device).reshape(-1)
    events = torch.as_tensor(events, dtype=log_risk.dtype, device=log_risk.device).reshape(-1)
    finite = torch.isfinite(durations) & torch.isfinite(events)
    durations, events = durations[finite], events[finite]
    if log_risk.numel() != durations.numel():
        raise ValueError("Cox scores and finite duration/event targets must have matching lengths")
    if durations.numel() == 0:
        return log_risk.sum() * 0.0

    order = torch.argsort(durations, descending=True, stable=True)
    durations, events, log_risk = durations[order], events[order], log_risk[order]
    log_cumulative_risk = torch.logcumsumexp(log_risk, dim=0)
    _, group_counts = torch.unique_consecutive(durations, return_counts=True)
    group_ends = torch.cumsum(group_counts, dim=0) - 1
    log_denominator = torch.repeat_interleave(log_cumulative_risk[group_ends], group_counts)
    event_terms = (log_risk - log_denominator)[events > 0.5]
    if event_terms.numel() == 0:
        return log_risk.sum() * 0.0
    loss = -event_terms.sum()
    reduction = str(reduction).lower()
    if reduction in {"mean", "mean_events", "event_mean"}:
        return loss / event_terms.numel()
    if reduction != "sum":
        raise ValueError("reduction must be 'sum' or 'mean_events'")
    return loss


class BreslowBaseline:
    """Breslow baseline survival ``S_0`` at the unique training residual times."""

    def __init__(self, unique_times, cum_baseline_hazard):
        self.unique_times = np.asarray(unique_times, dtype=np.float64)
        self.cum_baseline_hazard = np.asarray(cum_baseline_hazard, dtype=np.float64)
        self.baseline_survival = np.exp(-self.cum_baseline_hazard)

    @classmethod
    def fit(cls, log_risk, events, times) -> "BreslowBaseline":
        """Fit on flat float64 log-risks, event flags and residual times.

        Port of ``fit_breslow_from_scores`` (finite-sample mask and checks) and
        of the Breslow estimator.
        """
        scores = np.asarray(log_risk, dtype=float).reshape(-1)
        times = np.asarray(times, dtype=float).reshape(-1)
        events = np.asarray(events, dtype=float).reshape(-1)
        keep = np.isfinite(scores) & np.isfinite(times) & np.isfinite(events)
        if not np.any(keep):
            raise ValueError("Cannot fit a Breslow baseline without finite samples")
        scores, times, observed = scores[keep], times[keep], events[keep] > 0.5
        if not np.any(observed):
            raise ValueError("Cannot fit a Breslow baseline without observed events")

        order = np.argsort(times, kind="mergesort")
        risk = np.exp(scores)[order]
        sorted_times = times[order]
        sorted_events = observed[order]
        # Unique times (exact equality) and the size / number of events of each group.
        new_group = np.empty(sorted_times.size, dtype=bool)
        new_group[0] = True
        new_group[1:] = sorted_times[1:] != sorted_times[:-1]
        starts = np.flatnonzero(new_group)
        sizes = np.diff(np.append(starts, sorted_times.size))
        unique_times = sorted_times[starts]
        n_events = np.add.reduceat(sorted_events.astype(int), starts)
        # Sum of exp(g) of each tied group, summed exactly as ``risk[k:k+d].sum()``.
        group_sums = risk[starts].copy()
        for index in np.flatnonzero(sizes > 1):
            start = starts[index]
            group_sums[index] = risk[start:start + sizes[index]].sum()
        # Risk-set denominators: total, then sequential subtraction of the groups.
        divisor = np.subtract.accumulate(np.concatenate(([np.sum(risk)], group_sums[:-1])))
        cum_hazard = np.cumsum(n_events / divisor)
        return cls(unique_times, cum_hazard)

    def survival_at(self, horizons) -> np.ndarray:
        """``S_0`` at the first unique time ``>= h`` for each ``h`` (clipped to the range)."""
        requested = np.asarray(horizons)
        indices = np.searchsorted(self.unique_times, requested, side="left")
        indices = np.clip(indices, 0, len(self.unique_times) - 1)
        return self.baseline_survival[indices]

    def state_dict(self) -> dict:
        return {"unique_times": self.unique_times, "cum_baseline_hazard": self.cum_baseline_hazard}

    @classmethod
    def from_state_dict(cls, state: dict) -> "BreslowBaseline":
        return cls(state["unique_times"], state["cum_baseline_hazard"])


def survival_at_horizon(log_risk, baseline: BreslowBaseline, horizon: float) -> np.ndarray:
    """``S(H | z) = S_0(u*)^{exp(g)}`` (float64), ``exp`` in the dtype of ``log_risk``.

    Port of the fast path of ``dcph_utilities.predict_survival`` for a single
    horizon (non-finite log-risks give NaN, as the slow path did).
    """
    log_risk = np.asarray(log_risk)
    base = baseline.survival_at(np.asarray([float(horizon)], dtype=float))
    return np.power(base[None, :], np.exp(log_risk).reshape(-1)[:, None])[:, 0].reshape(log_risk.shape)


def horizon_risk(log_risk, baseline: BreslowBaseline, horizon: float) -> np.ndarray:
    """``clip(1 - S(H | z), 0, 1)`` (float64), as ``_predict_prefix_dcph_risk_horizon``."""
    return np.clip(1.0 - survival_at_horizon(log_risk, baseline, horizon), 0.0, 1.0)


def build_dcph(input_dim: int, encoder_config: dict | None, model_config: dict | None = None) -> DCPHNetwork:
    """Build a :class:`DCPHNetwork` (``model_config`` has no options)."""
    if model_config:
        raise ValueError(f"unknown DCPH model options: {sorted(model_config)}")
    return DCPHNetwork(input_dim, encoder_config)
