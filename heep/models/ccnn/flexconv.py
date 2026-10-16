"""Causal separable FlexConv with a Gaussian mask (the CCNN convolution layer).

Port of ``fusion-dp/ckconv/nn/ckconv.py::CKConvBase`` and
``fusion-dp/ckconv/nn/flexconv.py`` (``FlexConvBase``, ``SeparableFlexConv``,
``gaussian_mask``, ``gaussian_inv_thresh``, ``gaussian_min_root``) for the
configuration used in the paper (``conv.type=SeparableFlexConv``,
``conv.causal=true``, ``conv.use_fft=true``, ``conv.bias=true``,
``kernel.type=MAGNet``, ``kernel.size=same``, ``kernel.chang_initialize=true``,
``mask.type=gaussian``, ``mask.dynamic_cropping=true``,
``mask.learn_mean=false``).  Sigmoid/Hann masks, centred (non-causal)
cropping, non-separable FlexConv/CKConv, other kernel networks, 2-D/3-D data
and the stored ``conv_kernel`` used by logging hooks were dropped.  Code
derived from fusion-dp / ckconv (MIT licence, Copyright (c) 2022 David
Knigge); see :mod:`heep.models.ccnn`.

Behaviour that matters for reproduction (kept exactly):

* **Kernel length is fixed lazily.** ``kernel.size=same`` sets the persistent
  buffer ``train_length`` to the sequence length of the *first* input the layer
  sees; relative positions are ``linspace(-1, 1, train_length)`` from then on
  (saved in checkpoints).  In the original runs the first forward was
  PyTorch Lightning's sanity check on the first monitor batch (see
  :mod:`heep.training.train_ccnn`).
* **Chang initialisation** happens in that first forward: the kernel network's
  output layer is scaled by ``sqrt(1 / K)`` with ``K`` the cropped kernel
  length (persistent flag ``initialized``).
* **Dynamic cropping.** Positions left of the Gaussian mask's lower
  ``threshold`` root (mean 1, width ``mask_width_param``) are discarded before
  the kernel network is evaluated, so the effective kernel length follows the
  learned mask width.
* **FFT switch.** The FFT convolution is used when the cropped kernel is longer
  than 50 samples, the direct convolution otherwise.
"""

from __future__ import annotations

import math

import torch

from . import functional
from .magnet import MAGNet, _linear1d

#: Kernels longer than this use the FFT convolution (hard-coded in the original).
FFT_MIN_KERNEL_SIZE = 50


def gaussian_mask(kernel_pos, mask_mean_param, mask_width_param):
    """``exp(-0.5 * sum_d ((p - mean) / width)^2)`` with the original ``1e-8`` guard."""
    return torch.exp(
        -0.5
        * (1.0 / (mask_width_param**2 + 1e-8) * (kernel_pos - mask_mean_param) ** 2).sum(1, keepdim=True)
    )


def gaussian_inv_thresh(thresh, mean, sigma):
    """Positions where the Gaussian mask equals ``thresh``: ``mean -/+ sigma sqrt(-2 log thresh)``."""
    aux = sigma * torch.sqrt(-2.0 * torch.log(thresh))
    return torch.stack([mean - aux, mean + aux], dim=1)


def gaussian_min_root(thresh, mean, sigma):
    """Smaller root of the Gaussian mask threshold (causal cropping point)."""
    return torch.min(gaussian_inv_thresh(thresh, mean, sigma))


class SeparableFlexConv(torch.nn.Module):
    """Depthwise continuous-kernel convolution with a learned Gaussian mask, then a point-wise mixer.

    Input and output are channels-first ``[B, C, T]``.  Parameter and buffer
    names equal those of the original ``ckconv.nn.SeparableFlexConv`` so
    original state dicts load unchanged.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_hidden: int = 8,
        kernel_layers: int = 1,
        kernel_omega_0: float = 9.54596,
        mask_init_value: float = 0.075,
        mask_threshold: float = 0.1,
        use_fft: bool = True,
    ):
        super().__init__()
        # FlexConvBase: Gaussian mask -> spatial extent used to place the Gabor centres.
        init_spatial_value = mask_init_value * 1.667

        # CKConvBase: kernel network with one output per input channel (separable).
        self.Kernel = MAGNet(
            hidden_channels=kernel_hidden,
            out_channels=in_channels,
            no_layers=kernel_layers,
            omega_0=kernel_omega_0,
            init_spatial_value=init_spatial_value,
        )
        self.bias = torch.nn.Parameter(torch.Tensor(in_channels))
        self.bias.data.fill_(value=0.0)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.conv_use_fft = bool(use_fft)
        self.register_buffer("train_length", torch.zeros(1).int(), persistent=True)
        self.register_buffer("initialized", torch.zeros(1).bool(), persistent=True)
        self.register_buffer("linspace_stepsize", torch.zeros(1), persistent=False)
        self.register_buffer("kernel_positions", torch.zeros(1), persistent=False)

        # FlexConvBase: learnable mask width, fixed mean at the current time step (+1).
        self.mask_width_param = torch.nn.Parameter(torch.Tensor([mask_init_value]))
        self.register_buffer("mask_mean_param", torch.Tensor([1.0]))
        self.register_buffer("mask_threshold", mask_threshold * torch.ones(1), persistent=True)

        # SeparableFlexConv: point-wise channel mixer.
        self.channel_mixer = _linear1d(in_channels, out_channels, bias=True)
        torch.nn.init.kaiming_normal_(self.channel_mixer.weight)
        with torch.no_grad():
            self.channel_mixer.bias.fill_(0.0)

    # ------------------------------------------------------------------ kernel
    def handle_kernel_positions(self, x: torch.Tensor) -> torch.Tensor:
        """Relative positions ``[1, 1, train_length]``; fixes ``train_length`` on first use."""
        if self.kernel_positions.shape[-1] == 1:
            if self.train_length[0] == 0:
                self.train_length[0] = x.shape[-1]
            positions = torch.linspace(-1, 1, steps=int(self.train_length[0])).view(1, 1, -1)
            self.kernel_positions = positions.type_as(self.kernel_positions)
            self.linspace_stepsize = ((1.0 - (-1.0)) / (self.train_length[0] - 1)).type_as(
                self.linspace_stepsize
            )
        return self.kernel_positions

    def crop_kernel_positions_causal(self, kernel_pos: torch.Tensor, root) -> torch.Tensor:
        """Drop positions left of ``root`` (none when ``|root| >= 1``)."""
        if abs(root) >= 1.0:
            return kernel_pos
        index = torch.floor((root + 1.0) / self.linspace_stepsize).int().item()
        return kernel_pos[..., index:]

    def chang_initialization(self, kernel_positions: torch.Tensor) -> None:
        """Scale the kernel output layer by ``sqrt(1 / K)`` once (Chang et al., 2020)."""
        if not self.initialized[0]:
            with torch.no_grad():
                kernel_size = kernel_positions.reshape(*kernel_positions.shape[:-1], -1).shape[-1]
                self.Kernel.output_linear.weight.data *= math.sqrt(1.0 / kernel_size)
            self.initialized[0] = True

    def construct_masked_kernel(self, x: torch.Tensor) -> torch.Tensor:
        """Sample the (cropped) kernel network and multiply by the Gaussian mask: ``[1, C, K]``."""
        kernel_pos = self.handle_kernel_positions(x)
        with torch.no_grad():
            root = gaussian_min_root(self.mask_threshold, self.mask_mean_param, self.mask_width_param)
            kernel_pos = self.crop_kernel_positions_causal(kernel_pos, root)
        self.chang_initialization(kernel_pos)
        conv_kernel = self.Kernel(kernel_pos).view(-1, x.shape[1], *kernel_pos.shape[2:])
        mask = gaussian_mask(
            kernel_pos,
            self.mask_mean_param.view(1, -1, 1),
            self.mask_width_param.view(1, -1, 1),
        )
        return mask * conv_kernel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        conv_kernel = self.construct_masked_kernel(x)
        size = torch.tensor(conv_kernel.shape[2:])
        if self.conv_use_fft and torch.all(size > FFT_MIN_KERNEL_SIZE):
            out = functional.fftconv1d(x, conv_kernel, self.bias)
        else:
            out = functional.conv1d(x, conv_kernel, self.bias)
        return self.channel_mixer(out)
