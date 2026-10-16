"""Fixed-horizon EEP networks: Hard EEP / TLS logit head and survTLS hazard head.

Port of ``models/tls_original.py::TLSOriginalSequenceEncoder`` (and
``build_tls_original``) of the research repository:

* :class:`BinaryEEPNetwork` - shared encoder + one linear logit per timestep
  (Hard EEP with ``q_kro`` and TLS with ``q_exp_param``).  Alarm score
  ``sigmoid(logit)``.
* :class:`SurvTLSNetwork` - shared encoder + ``K = ceil(t_max / dt)`` linear
  hazard logits per timestep.  The alarm score is the q_exp priority risk
  (:func:`heep.models.targets.priority_risk_from_hazard_logits` with
  ``h_max = h_true``), mapped to a logit with ``torch.finfo`` clamping exactly
  as ``survtls_priority_logits``; the output bias is initialised to the logit
  of the training-set mean hazard labels.

Both expose ``alarm_logits(x, lengths)`` so that prediction code can use
``torch.sigmoid(model.alarm_logits(x, lengths))`` for every method.
"""

from __future__ import annotations

import torch

from .encoder import build_encoder
from .targets import (
    horizon_bins,
    mean_hazard_labels_from_time_until,
    priority_risk_from_hazard_logits,
)

METHODS = ("hard_eep", "tls", "survtls")


class OutputLinear(torch.nn.Linear):
    @property
    def out_channels(self):
        return self.out_features


def _mask_time(values, lengths):
    if lengths is None:
        return values
    lengths = torch.as_tensor(lengths, device=values.device, dtype=torch.long)
    steps = torch.arange(values.shape[1], device=values.device).unsqueeze(0)
    invalid = steps >= lengths.unsqueeze(1)
    if values.ndim == 3:
        invalid = invalid.unsqueeze(-1)
    return values.masked_fill(invalid, 0.0)


class BinaryEEPNetwork(torch.nn.Module):
    """Shared encoder followed by a per-timestep logit (Hard EEP and TLS)."""

    def __init__(self, input_dim: int, encoder_config: dict | None = None):
        super().__init__()
        self.representation = build_encoder(input_dim, encoder_config)
        self.out_layer = OutputLinear(self.representation.output_dim, 1)

    def forward(self, x, lengths=None):
        """Logits ``[B, T]`` (zero beyond ``lengths``) for ``x [B, T, C]``."""
        out = self.representation(x, lengths)
        logits = self.out_layer(out).squeeze(-1)
        return _mask_time(logits, lengths)

    def alarm_logits(self, x, lengths=None):
        return self.forward(x, lengths)


class SurvTLSNetwork(torch.nn.Module):
    """Shared encoder followed by ``K`` discrete-hazard logits per timestep."""

    def __init__(
        self,
        input_dim: int,
        encoder_config: dict | None = None,
        *,
        time_step_seconds: float,
        t_max_seconds: float,
        alarm_h_max_seconds: float,
        gamma: float = 25.0,
    ):
        super().__init__()
        self.time_step_seconds = float(time_step_seconds)
        self.t_max_seconds = float(t_max_seconds)
        self.alarm_h_max_seconds = float(alarm_h_max_seconds)
        self.gamma = float(gamma)
        num_bins = horizon_bins(self.t_max_seconds, self.time_step_seconds)
        self.representation = build_encoder(input_dim, encoder_config)
        self.out_layer = OutputLinear(self.representation.output_dim, num_bins)

    @property
    def num_bins(self) -> int:
        return int(self.out_layer.out_features)

    def forward(self, x, lengths=None):
        """Hazard logits ``[B, T, K]`` (zero beyond ``lengths``)."""
        out = self.representation(x, lengths)
        logits = self.out_layer(out).squeeze(-1)
        return _mask_time(logits, lengths)

    def priority_logits(self, hazard_logits):
        risk = priority_risk_from_hazard_logits(
            hazard_logits,
            time_step_seconds=self.time_step_seconds,
            h_max_seconds=self.alarm_h_max_seconds,
            gamma=self.gamma,
        )
        eps = torch.finfo(risk.dtype).eps
        return torch.logit(risk.clamp(eps, 1.0 - eps))

    def alarm_logits(self, x, lengths=None):
        """Logit of the priority risk ``[B, T]`` (zero beyond ``lengths``)."""
        return _mask_time(self.priority_logits(self.forward(x, lengths)), lengths)

    @torch.no_grad()
    def initialize_bias(self, time_until_disrupts, lengths, length_scale: float, eps: float = 1.0e-8):
        """Set the output bias to ``logit`` of the mean hazard labels of a dataset."""
        means = mean_hazard_labels_from_time_until(
            time_until_disrupts,
            lengths,
            num_bins=self.num_bins,
            time_step_seconds=self.time_step_seconds,
            length_scale=length_scale,
            eps=eps,
        ).to(device=self.out_layer.bias.device, dtype=self.out_layer.bias.dtype)
        self.out_layer.bias.copy_(torch.logit(means.clamp(eps, 1.0 - eps)))


def build_network(method: str, input_dim: int, encoder_config: dict | None, target: dict):
    """Build the network for ``method`` from the resolved ``target`` section.

    ``target`` must contain ``h_true`` and, for survTLS, ``time_step``,
    ``t_max`` and ``gamma`` (see :func:`heep.training.train.resolve_target`).
    """
    if method in ("hard_eep", "tls"):
        return BinaryEEPNetwork(input_dim, encoder_config)
    if method == "survtls":
        if float(target["t_max"]) + 1.0e-8 < float(target["h_true"]):
            raise ValueError("survTLS t_max must cover the loss horizon")
        return SurvTLSNetwork(
            input_dim,
            encoder_config,
            time_step_seconds=float(target["time_step"]),
            t_max_seconds=float(target["t_max"]),
            alarm_h_max_seconds=float(target["h_true"]),
            gamma=float(target["gamma"]),
        )
    raise ValueError(f"method must be one of {METHODS}, got {method!r}")
