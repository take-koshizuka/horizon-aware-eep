"""Deep Survival Machines (Weibull mixture) on top of the shared causal encoder.

Port of the "fair" (``training_protocol=tls_fair``) prefix DSM of the research
repository:

* ``src/disruption_detect/prefix_dsm.py::PrefixDeepSurvivalMachinesTorch``
  (encoder + DSM head, ``forward_padded_parameters``);
* ``src/disruption_detect/dsm_nll.py`` (``_component_log_terms`` Weibull branch,
  ``PrefixDsmNllShotMeanObjective``, ``UnconditionalDsmNllShotMeanObjective``);
* the vendored auton-survival package,
  ``auton-survival/auton_survival/models/dsm/dsm_torch.py`` (``_init_dsm_layers``),
  ``losses.py`` (``_weibull_cdf``) and ``utilities.py`` (``pretrain_dsm``).

Model.  For the encoded prefix ``z`` (``[B, T, D]``) the head returns, per
landmark, ``M = k`` Weibull components with

* ``shape = SELU(W_k z + b_k) + beta_k``  (log Weibull shape),
* ``scale = SELU(W_s z + b_s) + beta_s``  (log Weibull rate),
* ``logits = (W_g z) / temp``            (mixture gate, ``temp = 1000``),

so ``log S_m(t) = -(exp(scale_m) t)^{exp(shape_m)}`` and
``log f_m(t) = shape_m + scale_m + (exp(shape_m) - 1)(scale_m + log t) + log S_m(t)``.
The mixture survival is ``S(t) = sum_m softmax(logits)_m S_m(t)``.  Only the
single-risk Weibull model used in the paper is kept (no Normal/LogNormal, no
competing risks).  ``beta_k, beta_s`` are initialised to ``-1`` and then set by
the unconditional pretraining (:func:`pretrain_weibull`).

Loss (:func:`dsm_nll_shotmean`).  Every valid landmark contributes
``-log f(R)`` (disruptive shot, ``delta = 1``) or ``-discount * log S(R)``
(non-disruptive shot, censored at the end of the shot); the per-landmark terms
are averaged over time within a shot and then over the shots of the batch.
With ``elbo=False`` (the setting of every paper run, see
``auton_survival_adapter._fit_dsm``) the mixture likelihood is exact
(``logsumexp``); ``elbo=True`` gives auton-survival's lower bound
``sum_m w_m log f_m``.

Alarm score (:meth:`DSMNetwork.horizon_risk`): ``F(H | z) = 1 - S(H | z)``
clipped to ``[0, 1]``, ``H`` = training horizon.

Credit: the Weibull-mixture parameterization, the gate temperature, the
unconditional pretraining and its stopping rule are ported from auton-survival
(https://github.com/autonlab/auton-survival), distributed under the MIT
License, Copyright (c) 2020 Carnegie Mellon University, Auton Lab:

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in
    all copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import torch

from .encoder import build_encoder

#: Defaults of ``DSMBase`` / ``PrefixDeepSurvivalMachines`` used by every paper run.
DEFAULT_TEMP = 1000.0
DEFAULT_DISCOUNT = 1.0


def _length_mask(lengths, steps, device):
    lengths = torch.as_tensor(lengths, device=device, dtype=torch.long)
    return torch.arange(steps, device=device).unsqueeze(0) < lengths.unsqueeze(1)


def weibull_log_terms(shape: torch.Tensor, scale: torch.Tensor, durations: torch.Tensor):
    """Component log-density and log-survival of the Weibull mixture.

    ``shape``/``scale`` are ``[..., k]``; ``durations`` is ``[...]``.  Exact
    port of ``dsm_nll._component_log_terms`` (Weibull branch), which follows
    auton-survival's ``_weibull_loss``.
    """
    t = durations.unsqueeze(-1)
    log_t = torch.log(t)
    log_survival = -torch.pow(torch.exp(scale) * t, torch.exp(shape))
    log_density = shape + scale + (torch.exp(shape) - 1.0) * (scale + log_t) + log_survival
    return log_density, log_survival


def masked_shot_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean over valid timesteps of each shot, then over shots with >= 1 valid step."""
    mask_values = mask.to(dtype=values.dtype)
    counts = mask_values.sum(dim=1)
    per_shot = (values * mask_values).sum(dim=1) / counts.clamp_min(1.0)
    valid = counts > 0
    return per_shot[valid].mean() if valid.any() else values.sum() * 0.0


def per_shot_mean(values: torch.Tensor, mask: torch.Tensor):
    """``(per_shot_means, has_valid)`` used to aggregate a split in batches."""
    mask_values = mask.to(dtype=values.dtype)
    counts = mask_values.sum(dim=1)
    return (values * mask_values).sum(dim=1) / counts.clamp_min(1.0), counts > 0


def dsm_timestep_nll(shape, scale, logits, durations, events, mask, *, elbo=False,
                     discount=DEFAULT_DISCOUNT):
    """Per-landmark negative log-likelihood ``[B, T]`` and the valid mask.

    Port of ``PrefixDsmNllShotMeanObjective.__call__`` up to the aggregation.
    ``durations``/``events`` are ``[B, T]`` (NaN at padding); ``mask`` marks
    real timesteps.  Disruptive landmarks (``events == 1``) contribute
    ``-log f(R)``, the others ``-discount * log S(R)``.
    """
    durations = durations.to(dtype=shape.dtype, device=shape.device)
    events = events.to(dtype=shape.dtype, device=shape.device)
    mask = mask.to(device=shape.device)
    if durations.shape != mask.shape or events.shape != mask.shape:
        raise ValueError("DSM durations/events must align with the padded timesteps")
    valid = mask & torch.isfinite(durations) & torch.isfinite(events)
    safe_durations = torch.where(
        valid,
        durations.clamp_min(torch.finfo(durations.dtype).tiny),
        torch.ones_like(durations),
    )
    log_density, log_survival = weibull_log_terms(shape, scale, safe_durations)
    if elbo:
        weights = torch.nn.functional.softmax(logits, dim=-1)
        event_ll = (weights * log_density).sum(dim=-1)
        censor_ll = (weights * log_survival).sum(dim=-1)
    else:
        log_weights = torch.nn.functional.log_softmax(logits, dim=-1)
        event_ll = torch.logsumexp(log_weights + log_density, dim=-1)
        censor_ll = torch.logsumexp(log_weights + log_survival, dim=-1)
    is_event = events == 1
    per_timestep = torch.where(is_event, -event_ll, -float(discount) * censor_ll)
    per_timestep = torch.where(valid, per_timestep, torch.zeros_like(per_timestep))
    return per_timestep, valid


def dsm_nll_shotmean(shape, scale, logits, durations, events, mask, *, elbo=False,
                     discount=DEFAULT_DISCOUNT) -> torch.Tensor:
    """DSM mixture NLL averaged over time within each shot and then over shots."""
    per_timestep, valid = dsm_timestep_nll(
        shape, scale, logits, durations, events, mask, elbo=elbo, discount=discount
    )
    return masked_shot_mean(per_timestep, valid)


def unconditional_weibull_nll_shotmean(shape, scale, durations, events) -> torch.Tensor:
    """Shot-balanced NLL of one unconditional Weibull (mixture pretraining).

    Port of ``UnconditionalDsmNllShotMeanObjective`` (``k = 1``, no discount).
    ``shape``/``scale`` are 1-element parameters; ``durations``/``events`` are
    ``[N, T]`` with NaN padding.
    """
    valid = torch.isfinite(durations) & torch.isfinite(events)
    safe_durations = torch.where(
        valid,
        durations.clamp_min(torch.finfo(durations.dtype).tiny),
        torch.ones_like(durations),
    )
    shape = shape.view(1, 1, -1).expand(*durations.shape, -1)
    scale = scale.view(1, 1, -1).expand(*durations.shape, -1)
    log_density, log_survival = weibull_log_terms(shape, scale, safe_durations)
    event_ll = log_density.sum(dim=-1)
    censor_ll = log_survival.sum(dim=-1)
    is_event = events == 1
    per_timestep = torch.where(is_event, -event_ll, -censor_ll)
    per_timestep = torch.where(valid, per_timestep, torch.zeros_like(per_timestep))
    return masked_shot_mean(per_timestep, valid)


class DSMNetwork(torch.nn.Module):
    """Shared causal encoder followed by the single-risk Weibull DSM head.

    Construction order (encoder, ``shape``/``scale``, ``gate``, ``scaleg``,
    ``shapeg``) is that of ``PrefixDeepSurvivalMachinesTorch`` so that the same
    torch seed gives the same initial weights.  The original casts the module
    to float64 before training; :func:`heep.training.train_survival` does the
    same.
    """

    def __init__(self, input_dim: int, encoder_config: dict | None = None, *, k: int = 3,
                 temp: float = DEFAULT_TEMP, discount: float = DEFAULT_DISCOUNT,
                 distribution: str = "Weibull"):
        super().__init__()
        if str(distribution).lower() != "weibull":
            raise ValueError("only the Weibull DSM of the paper is implemented")
        self.k = int(k)
        if self.k < 1:
            raise ValueError("k must be at least 1")
        self.temp = float(temp)
        self.discount = float(discount)
        self.representation = build_encoder(input_dim, encoder_config)
        hidden = int(self.representation.output_dim)
        self.act = torch.nn.SELU()
        self.shape = torch.nn.Parameter(-torch.ones(self.k))
        self.scale = torch.nn.Parameter(-torch.ones(self.k))
        self.gate = torch.nn.Linear(hidden, self.k, bias=False)
        self.scaleg = torch.nn.Linear(hidden, self.k, bias=True)
        self.shapeg = torch.nn.Linear(hidden, self.k, bias=True)

    def forward(self, x, lengths=None):
        """``(shape, scale, logits)``, each ``[B, T, k]``, zero beyond ``lengths``."""
        z = self.representation(x, lengths)
        shape = self.act(self.shapeg(z)) + self.shape
        scale = self.act(self.scaleg(z)) + self.scale
        logits = self.gate(z) / self.temp
        if lengths is not None:
            padded = ~_length_mask(lengths, z.shape[1], z.device).unsqueeze(-1)
            shape = shape.masked_fill(padded, 0.0)
            scale = scale.masked_fill(padded, 0.0)
            logits = logits.masked_fill(padded, 0.0)
        return shape, scale, logits

    @staticmethod
    def log_survival_from_parameters(shape, scale, logits, horizon: float) -> torch.Tensor:
        """Mixture ``log S(H)`` ``[...]`` (port of auton-survival ``_weibull_cdf``).

        As in ``_weibull_cdf`` (``torch.tensor(t_horizon).double()``) the horizon
        is first stored in a float32 tensor, i.e. ``H`` is rounded to float32.
        """
        log_weights = torch.nn.functional.log_softmax(logits, dim=-1)
        t = torch.tensor(float(horizon), dtype=torch.float32).to(device=shape.device, dtype=torch.float64)
        components = -torch.pow(torch.exp(scale) * t, torch.exp(shape))
        return torch.logsumexp(components + log_weights, dim=-1)

    def log_survival(self, x, lengths, horizon: float) -> torch.Tensor:
        """Mixture ``log S(H | z_t)`` for every timestep, ``[B, T]``."""
        return self.log_survival_from_parameters(*self.forward(x, lengths), horizon)

    @torch.no_grad()
    def horizon_risk(self, x, lengths, horizon: float) -> np.ndarray:
        """``clip(1 - S(H | z_t), 0, 1)`` as float64 numpy ``[B, T]``.

        ``exp`` is taken in numpy as in ``_predict_recurrent_dsm_risk_horizon``.
        Positions beyond ``lengths`` are meaningless.
        """
        log_s = self.log_survival(x, lengths, horizon).detach().cpu().numpy().astype("float64")
        return np.clip(1.0 - np.exp(log_s), 0.0, 1.0)

    @torch.no_grad()
    def fill_distribution(self, shape: float, scale: float) -> None:
        """Set every component's base ``shape``/``scale`` (end of pretraining)."""
        self.shape.data.fill_(float(shape))
        self.scale.data.fill_(float(scale))


class _UnconditionalWeibull(torch.nn.Module):
    """Pretraining model of ``pretrain_dsm``: one unconditional Weibull.

    auton-survival instantiates ``DeepSurvivalMachinesTorch(1, 1)``, whose
    unused gate/scale/shape linear layers draw from the global torch RNG.  They
    are created here in the same order so that the RNG state after pretraining
    (which drives the epoch shuffles) is the same as in the original runs.
    """

    def __init__(self):
        super().__init__()
        self.shape = torch.nn.Parameter(-torch.ones(1))
        self.scale = torch.nn.Parameter(-torch.ones(1))
        self.gate = torch.nn.Linear(1, 1, bias=False)    # unused (RNG parity)
        self.scaleg = torch.nn.Linear(1, 1, bias=True)   # unused (RNG parity)
        self.shapeg = torch.nn.Linear(1, 1, bias=True)   # unused (RNG parity)

    def loss(self, durations, events):
        return unconditional_weibull_nll_shotmean(self.shape, self.scale, durations, events)


def pretrain_weibull(durations_train, events_train, durations_valid, events_valid, *,
                     n_iter: int = 10000, lr: float = 1.0e-2, threshold: float = 1.0e-4,
                     patience: int = 3, grad_clip: float | None = 1.0, device="cpu"):
    """Fit one unconditional Weibull to the training landmarks (DSM pretraining).

    Port of ``auton_survival.models.dsm.utilities.pretrain_dsm`` with the
    shot-balanced loss of the fair protocol and ``nonfinite_action =
    stop_and_evaluate``.  Full-batch Adam (``lr``) on the ``[N, T]``
    NaN-padded float64 duration/event matrices; after each step the loss on
    the validation (monitor) shots is recorded and the *original stopping
    rule* is applied: a counter is incremented whenever the validation loss
    changes by less than ``threshold`` from the previous step (it is never
    reset) and pretraining stops when it reaches ``patience``.  The final
    (not the best) parameters are returned, except after a non-finite
    loss/gradient, where the best validation state is restored.

    Gradients are clipped to ``grad_clip`` (the training ``grad_clip`` is passed
    through in the original).  Returns ``(shape, scale, history)``.
    """
    device = torch.device(device)
    durations_train = durations_train.to(device=device, dtype=torch.float64)
    events_train = events_train.to(device=device, dtype=torch.float64)
    durations_valid = durations_valid.to(device=device, dtype=torch.float64)
    events_valid = events_valid.to(device=device, dtype=torch.float64)

    premodel = _UnconditionalWeibull()
    premodel.double().to(device)
    optimizer = torch.optim.Adam(premodel.parameters(), lr=float(lr))
    max_norm = float("inf") if grad_clip is None or float(grad_clip) <= 0 else float(grad_clip)

    old_cost = math.inf
    patience_counter = 0
    costs = []
    history = {"max_iters": int(n_iter), "lr": float(lr), "threshold": float(threshold),
               "patience": int(patience), "stop_reason": "max_iters", "validation_loss": costs}
    best_state = copy.deepcopy(premodel.state_dict())

    def stop_nonfinite(reason):
        optimizer.zero_grad(set_to_none=True)
        premodel.load_state_dict(best_state)
        history["stop_reason"] = "nonfinite"
        history["nonfinite_reason"] = reason
        return premodel

    for _ in range(int(n_iter)):
        optimizer.zero_grad()
        loss = premodel.loss(durations_train, events_train)
        if not bool(torch.isfinite(loss).all().item()):
            stop_nonfinite("pretraining loss became non-finite")
            break
        loss.backward()
        try:
            torch.nn.utils.clip_grad_norm_(premodel.parameters(), max_norm=max_norm,
                                           error_if_nonfinite=True)
        except RuntimeError:
            stop_nonfinite("pretraining gradients became non-finite")
            break
        optimizer.step()
        with torch.no_grad():
            valid_loss = premodel.loss(durations_valid, events_valid)
        if not bool(torch.isfinite(valid_loss).all().item()):
            stop_nonfinite("pretraining validation loss became non-finite")
            break
        costs.append(float(valid_loss.detach().cpu().numpy()))
        if costs[-1] <= min(costs):
            best_state = copy.deepcopy(premodel.state_dict())
        if abs(costs[-1] - old_cost) < float(threshold):
            patience_counter += 1
            if patience_counter >= int(patience):
                history["stop_reason"] = "early_stopping"
                break
        old_cost = costs[-1]

    history["iterations"] = len(costs)
    shape = float(premodel.shape.detach().cpu())
    scale = float(premodel.scale.detach().cpu())
    history["shape"], history["scale"] = shape, scale
    return shape, scale, history


def build_dsm(input_dim: int, encoder_config: dict | None, model_config: dict | None) -> DSMNetwork:
    """Build a :class:`DSMNetwork` from the ``model`` section of a DSM config."""
    model_config = dict(model_config or {})
    return DSMNetwork(
        input_dim,
        encoder_config,
        k=int(model_config.get("k", 3)),
        temp=float(model_config.get("temp", DEFAULT_TEMP)),
        discount=float(model_config.get("discount", DEFAULT_DISCOUNT)),
        distribution=str(model_config.get("distribution", "Weibull")),
    )
