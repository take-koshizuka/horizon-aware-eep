"""Causal 1-D depthwise convolution (direct and FFT) for the CCNN.

Port of ``fusion-dp/ckconv/nn/functional/causal_conv.py`` (``causal_padding``,
``conv1d``, ``fftconv1d``) restricted to what the paper's CCNN uses: causal
padding and the *separable* (depthwise) case of ``SeparableFlexConv``.  The
non-causal ``padding`` helper and the non-separable (full) branches were
dropped.  Code derived from fusion-dp / ckconv (MIT licence, Copyright (c)
2022 David Knigge); see :mod:`heep.models.ccnn`.

Both functions take ``x [B, C, T]`` and a depthwise kernel ``[1, C, K]`` and
return ``[B, C, T]``; the output at time ``t`` only depends on ``x[..., :t+1]``.
The kernel is applied as a cross-correlation whose *last* tap multiplies the
current sample.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.fft
import torch.nn.functional as f


def causal_padding(x: torch.Tensor, kernel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Left-pad ``x`` by ``K - 1`` zeros; make an even-length kernel odd by a leading zero."""
    if kernel.shape[-1] % 2 == 0:
        kernel = f.pad(kernel, [1, 0], value=0.0)
    x = f.pad(x, [kernel.shape[-1] - 1, 0], value=0.0)
    return x, kernel


def conv1d(x: torch.Tensor, kernel: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Causal depthwise convolution with ``torch.nn.functional.conv1d``."""
    x, kernel = causal_padding(x, kernel)
    groups = kernel.shape[1]
    kernel = kernel.view(kernel.shape[1], 1, -1)
    return torch.nn.functional.conv1d(x, kernel, bias=bias, padding=0, groups=groups)


def fftconv1d(x: torch.Tensor, kernel: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Causal depthwise convolution computed in the Fourier domain.

    ``rfft(x) * conj(rfft(kernel))`` is the cross-correlation of the padded
    input with the kernel; the first ``T`` samples of the inverse transform are
    returned and the bias is added afterwards (as in the original).
    """
    x_shape = x.shape
    x, kernel = causal_padding(x, kernel)
    kernel = f.pad(kernel, [0, x.size(-1) - kernel.size(-1)])
    x_fr = torch.fft.rfft(x, dim=-1)
    kernel_fr = torch.conj(torch.fft.rfft(kernel, dim=-1))
    output_fr = kernel_fr * x_fr
    out = torch.fft.irfft(output_fr, dim=-1)[..., : x_shape[-1]]
    if bias is not None:
        out = out + bias.view(1, -1, 1)
    return out
