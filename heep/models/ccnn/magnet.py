"""MAGNet kernel generator (continuous kernel network) for 1-D sequences.

Port of ``fusion-dp/ckconv/nn/ck/magnet.py`` (``MAGNetLayer``, ``MAGNet``) and
``fusion-dp/ckconv/nn/ck/mfn.py`` (``MFNBase``, ``gaussian_window``) for the
paper's configuration: ``data_dim = 1``, non-steerable filters, bias on, and a
causal FlexConv (so the Gabor centres ``mu`` are drawn in
``[1 - init_spatial_value, 1]``, next to the current time step).  The
steerable/rotated windows, FourierNet, GaborNet, SIREN, MLP and RFNet kernels
were dropped.  Code derived from fusion-dp / ckconv (MIT licence, Copyright
(c) 2022 David Knigge); see :mod:`heep.models.ccnn`.

The kernel network maps relative positions ``[1, 1, K]`` (a linspace in
``[-1, 1]``) to kernel values ``[1, out_channels, K]``::

    h_0 = g_0(p)
    h_l = g_l(p) * W_l h_{l-1}            (l = 1..no_layers)
    k   = W_out h_L

with multiplicative Gabor filters
``g_l(p) = exp(-0.5 (gamma_l (p - mu_l))^2) * sin(W_l^g p + b_l^g)``.

The construction order (and hence the use of the global torch RNG) is the same
as the original, so a fixed seed gives identical initial weights.
"""

from __future__ import annotations

import numpy as np
import torch


def _linear1d(in_channels: int, out_channels: int, bias: bool = True) -> torch.nn.Conv1d:
    """``ckconv.nn.Linear1d``: a point-wise (kernel size 1) ``Conv1d``."""
    return torch.nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=1, bias=bias)


def gaussian_window(x: torch.Tensor, gamma: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    """``mfn.gaussian_window``: ``exp(-0.5 * sum_d (gamma (x - mu))^2)``."""
    return torch.exp(-0.5 * ((gamma * (x.unsqueeze(1) - mu)) ** 2).sum(2))


class MAGNetLayer(torch.nn.Module):
    """One multiplicative anisotropic Gabor filter bank (non-steerable, 1-D)."""

    def __init__(
        self,
        hidden_channels: int,
        omega_0: float,
        alpha: float,
        beta: float,
        init_spatial_value: float,
        data_dim: int = 1,
    ):
        super().__init__()
        # Causal 1-D kernels: centres near the last sequence element (position +1).
        if init_spatial_value != 1.0:
            mu = 1.0 - init_spatial_value * torch.rand(hidden_channels, data_dim)
        else:
            mu = init_spatial_value * (2 * torch.rand(hidden_channels, data_dim) - 1)
        self.mu = torch.nn.Parameter(mu)
        self.gamma = torch.nn.Parameter(
            torch.distributions.gamma.Gamma(alpha, beta).sample((hidden_channels, data_dim))
        )
        self.linear = _linear1d(data_dim, hidden_channels, bias=True)
        self.linear.weight.data *= (
            2 * np.pi * omega_0 * self.gamma.view(*self.gamma.shape, *((1,) * data_dim))
        )
        self.linear.bias.data.fill_(0.0)
        self.data_dim = data_dim
        self.omega_0 = omega_0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gauss_window = gaussian_window(
            x,
            self.gamma.view(1, *self.gamma.shape, *((1,) * self.data_dim)),
            self.mu.view(1, *self.mu.shape, *((1,) * self.data_dim)),
        )
        return gauss_window * torch.sin(self.linear(x))


class MAGNet(torch.nn.Module):
    """Multiplicative Anisotropic Gabor Network (``MFNBase`` + ``MAGNet``)."""

    def __init__(
        self,
        hidden_channels: int,
        out_channels: int,
        no_layers: int,
        omega_0: float,
        init_spatial_value: float,
        alpha: float = 6.0,
        beta: float = 1.0,
        data_dim: int = 1,
    ):
        super().__init__()
        # MFNBase: hidden and output point-wise linears (created before the filters).
        self.linears = torch.nn.ModuleList(
            [_linear1d(hidden_channels, hidden_channels, bias=True) for _ in range(no_layers)]
        )
        self.output_linear = _linear1d(hidden_channels, out_channels, bias=True)
        self.filters = torch.nn.ModuleList(
            [
                MAGNetLayer(
                    hidden_channels=hidden_channels,
                    omega_0=omega_0,
                    alpha=alpha / (layer + 1),
                    beta=beta,
                    init_spatial_value=init_spatial_value,
                    data_dim=data_dim,
                )
                for layer in range(no_layers + 1)
            ]
        )
        for lin in self.linears:
            torch.nn.init.kaiming_uniform_(lin.weight, nonlinearity="linear")
            lin.bias.data.fill_(1.0)
        torch.nn.init.kaiming_uniform_(self.output_linear.weight, nonlinearity="linear")
        self.output_linear.bias.data.fill_(0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.filters[0](x)
        for i in range(1, len(self.filters)):
            out = self.filters[i](x) * self.linears[i - 1](out)
        return self.output_linear(out)
