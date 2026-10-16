"""CCNN sequence classifier network (ResNet of S4-style blocks with SeparableFlexConvs).

Port of ``fusion-dp/models/resnet.py`` (``ResNetBase``, ``ResNet_sequence``)
and ``fusion-dp/models/modules/s4_block.py`` (``S4Block``) for the
architecture of every CCNN run of the paper (resolved configs, section
``net``): ``type=ResNet``, ``no_hidden=18``, ``no_blocks=2``,
``block.type=S4`` with ``prenorm=true``, ``norm=BatchNorm`` (1-D),
``nonlinearity=GELU``, ``block_width_factors=[0.0]`` (constant width, so no
shortcut projection), no downsampling, ``dropout=dropout_in=0`` and one
output channel (binary shot label).  The S4 convolution/encoder branch, other
residual block types (ResNet/TCN/PreAct), width factors, downsampling, the
(identity) zero-probability dropout layers and ``forward_unrolled`` were
dropped.  Code derived from fusion-dp / ckconv (MIT licence, Copyright (c)
2022 David Knigge); see :mod:`heep.models.ccnn`.

Network (channels-first ``x [B, C, T]``)::

    h = GELU(BN(FlexConv(x)))                                 # stem
    h = h + GELU(Linear(GELU(FlexConv(BN(h)))))               # S4Block x 2
    z = BN(h)                                                 # out_norm
    logit = Linear(mean_{t < len} z[:, :, t])                 # masked time average

Modules are created in the original order, so ``torch.manual_seed(s)`` before
construction reproduces the original initial weights, and parameter/buffer
names match the original state dict.
"""

from __future__ import annotations

import torch

from .flexconv import SeparableFlexConv
from .magnet import _linear1d

#: Architecture of the paper's CCNN (``net``, ``kernel``, ``mask``, ``conv`` sections).
DEFAULT_CCNN_CONFIG = {
    "hidden_channels": 18,
    "num_blocks": 2,
    "kernel_hidden": 8,
    "kernel_layers": 1,
    "kernel_omega_0": 9.54596,
    "mask_init_value": 0.075,
    "mask_threshold": 0.1,
    "use_fft": True,
}


class S4Block(torch.nn.Module):
    """Pre-norm residual block: ``x + GELU(Linear(GELU(FlexConv(BN(x)))))``."""

    def __init__(self, channels: int, conv_kwargs: dict):
        super().__init__()
        self.conv1 = SeparableFlexConv(channels, channels, **conv_kwargs)
        self.nonlinears = torch.nn.ModuleList((torch.nn.GELU(), torch.nn.GELU()))
        self.norm1 = torch.nn.BatchNorm1d(channels)
        self.linear1 = _linear1d(channels, channels)
        torch.nn.init.kaiming_normal_(self.linear1.weight)
        self.linear1.bias.data.fill_(value=0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.norm1(x)
        out = self.nonlinears[1](self.linear1(self.nonlinears[0](self.conv1(x))))
        return out + shortcut


class CCNN(torch.nn.Module):
    """``ResNet_sequence``: shot-level logit from a channels-first sequence batch."""

    def __init__(
        self,
        in_channels: int,
        *,
        hidden_channels: int = 18,
        num_blocks: int = 2,
        kernel_hidden: int = 8,
        kernel_layers: int = 1,
        kernel_omega_0: float = 9.54596,
        mask_init_value: float = 0.075,
        mask_threshold: float = 0.1,
        use_fft: bool = True,
    ):
        super().__init__()
        conv_kwargs = {
            "kernel_hidden": int(kernel_hidden),
            "kernel_layers": int(kernel_layers),
            "kernel_omega_0": float(kernel_omega_0),
            "mask_init_value": float(mask_init_value),
            "mask_threshold": float(mask_threshold),
            "use_fft": bool(use_fft),
        }
        self.in_channels = int(in_channels)
        self.conv1 = SeparableFlexConv(in_channels, hidden_channels, **conv_kwargs)
        self.norm1 = torch.nn.BatchNorm1d(hidden_channels)
        self.nonlinear = torch.nn.GELU()
        self.blocks = torch.nn.Sequential(
            *[S4Block(hidden_channels, conv_kwargs) for _ in range(int(num_blocks))]
        )
        self.out_layer = _linear1d(hidden_channels, 1)
        torch.nn.init.kaiming_normal_(self.out_layer.weight)
        self.out_layer.bias.data.fill_(value=0.0)
        self.out_norm = torch.nn.BatchNorm1d(hidden_channels)

    def flex_convs(self) -> list[SeparableFlexConv]:
        return [module for module in self.modules() if isinstance(module, SeparableFlexConv)]

    @property
    def kernel_train_length(self) -> int:
        """Sequence length that fixed the kernel positions (0 before the first forward)."""
        return int(self.conv1.train_length[0])

    def blocks_normed(self, x: torch.Tensor) -> torch.Tensor:
        out = self.nonlinear(self.norm1(self.conv1(x)))
        out = self.blocks(out)
        return self.out_norm(out)

    def forward(self, x: torch.Tensor, lengths) -> torch.Tensor:
        """Shot logits ``[B, 1]`` for ``x [B, C, T]`` and valid ``lengths [B]``.

        The time average uses weights ``1 / len`` on the first ``len`` steps
        (padding is excluded), computed in float32 exactly like the original
        per-row mask.
        """
        out = self.blocks_normed(x)
        lengths = torch.as_tensor(lengths, device=out.device)
        steps = torch.arange(out.shape[-1], device=out.device)
        valid = (steps.unsqueeze(0) < lengths.unsqueeze(1)).to(out.dtype)
        weights = valid / lengths.to(out.dtype).unsqueeze(1)
        out = (weights.unsqueeze(1) * out).sum(dim=-1, keepdim=True)
        out = self.out_layer(out)
        return out.squeeze(-1)
